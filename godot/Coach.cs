using Godot;
using System.Linq;
using System.Collections.Generic;

internal sealed class Coach(MatchController match, Tank self)
{
    private const float TurnTolerance = .106f;
    private readonly record struct Flight(Vector2 Start, Vector2 End, float Time);
    private readonly List<Flight> paths = new();
    private MatchRules Rules => match.Rules;

    internal static int Command(int drive, int turn, bool fire) => ((drive + 1) * 3 + turn + 1) * 2 + (fire ? 1 : 0);
    internal static int Guard(float[] board)
    {
        float cos = board[10], sin = board[11];
        int turn = Mathf.Abs(sin) > .055f || cos < 0 ? (sin >= 0 ? 1 : -1) : 0;
        float alignment = board[2] >= .59f ? .998f : .995f;
        return Command(0, turn, cos > alignment && board[13] > .5f && board[1] < .13f && board[2] < 1);
    }

    private void Trace(Vector2 start, Vector2 direction, float length, List<Flight> output)
    {
        float elapsed = 0;
        var space = match.GetWorld2D().DirectSpaceState;
        for (int i = 0; i < 3 && length > 1; i++)
        {
            var end = start + direction * length;
            using var query = PhysicsRayQueryParameters2D.Create(start, end, 1);
            var wall = space.IntersectRay(query);
            if (wall.Count == 0) { output.Add(new(start, end, elapsed)); break; }
            Vector2 normal = wall["normal"].AsVector2(), hit = wall["position"].AsVector2();
            float distance = start.DistanceTo(hit);
            if (distance < .15f) break;
            float radius = Rules.ShotRadius / Mathf.Max(.25f, -direction.Dot(normal));
            float travel = Mathf.Max(.1f, distance - Mathf.Min(radius, distance * .85f));
            end = start + direction * travel;
            output.Add(new(start, end, elapsed));
            elapsed += travel / Rules.ShotSpeed;
            start = end + normal * .05f;
            direction = direction.Bounce(normal);
            length -= travel;
        }
    }

    private (float foe, float own) Shot(Vector2 direction, Tank enemy)
    {
        Vector2 muzzle = self.Position + direction * Rules.Muzzle;
        if (!match.ClearLine(self.Position, muzzle, Rules.ShotRadius)) return (float.PositiveInfinity, float.PositiveInfinity);
        paths.Clear();
        Trace(muzzle, direction, 550, paths);
        float foe = float.PositiveInfinity, own = float.PositiveInfinity;
        float radius = Rules.TankRadius + Rules.ShotRadius - 2;
        for (int i = 0; i < paths.Count; i++)
        {
            var segment = paths[i];
            var enemyPoint = Geometry2D.GetClosestPointToSegment(enemy.Position, segment.Start, segment.End);
            if (enemyPoint.DistanceTo(enemy.Position) < radius)
                foe = Mathf.Min(foe, segment.Time + segment.Start.DistanceTo(enemyPoint) / Rules.ShotSpeed);
            if (i == 0) continue;
            var ownPoint = Geometry2D.GetClosestPointToSegment(self.Position, segment.Start, segment.End);
            if (ownPoint.DistanceTo(self.Position) < radius)
                own = Mathf.Min(own, segment.Time + segment.Start.DistanceTo(ownPoint) / Rules.ShotSpeed);
        }
        return (foe, own);
    }

    private bool ShouldFire(float heading, Tank enemy)
    {
        var dir = Vector2.Right.Rotated(heading);
        var straight = Shot(dir, enemy);
        if (self.Effect != Power.Burst || self.InFlight >= Rules.Capacity - 1)
            return float.IsFinite(straight.foe) && straight.foe < straight.own;
        float hit = straight.foe, danger = straight.own;
        for (int i = 1; i <= 2 && self.InFlight + i < Rules.Capacity; i++)
        {
            var side = Shot(dir.Rotated(i == 1 ? -.5f : .5f), enemy);
            hit = Mathf.Min(hit, side.foe);
            danger = Mathf.Min(danger, side.own);
        }
        return float.IsFinite(hit) && hit < danger && danger > .55f;
    }

    internal int Ambush(float[] board, Tank enemy)
    {
        int guard = Guard(board);
        if (board[13] > .5f || !enemy.Visible)
            return guard;

        float turnStep = Mathf.DegToRad(Rules.TurnDegrees) / 15;
        bool loaded = board[1] < .13f && self.InFlight < Rules.Capacity;
        for (int offset = 0; offset <= 5; offset++)
        {
            float angle = offset * turnStep;
            if (ShouldFire(self.Rotation + angle, enemy))
                return Command(0, offset == 0 ? 0 : 1, offset <= 1 && loaded);
            if (offset > 0 && ShouldFire(self.Rotation - angle, enemy))
                return Command(0, -1, offset == 1 && loaded);
        }
        return guard;
    }

    private int? Dodge(Tank enemy)
    {
        var flights = new List<Flight>();
        foreach (var shot in match.Shots)
        {
            if (shot.Position.DistanceSquaredTo(self.Position) > 285 * 285) continue;
            Trace(shot.Position, shot.Direction, Mathf.Min(.76f, shot.Life) * Rules.ShotSpeed, flights);
        }
        if (flights.Count == 0) return null;
        float radius = Rules.TankRadius + Rules.ShotRadius + 4;
        float hitTime = 1;
        foreach (var segment in flights)
        {
            var point = Geometry2D.GetClosestPointToSegment(self.Position, segment.Start, segment.End);
            if (point.DistanceTo(self.Position) < radius)
                hitTime = Mathf.Min(hitTime, segment.Time + point.DistanceTo(segment.Start) / Rules.ShotSpeed);
        }
        if (hitTime >= 1) return null;

        float best = float.NegativeInfinity;
        int candidate = Command(0, 0, false);
        float end = Mathf.Min(.76f, hitTime + .16f);
        for (int gear = -1; gear <= 1; gear++)
            for (int turn = -1; turn <= 1; turn++)
            {
                var p = self.Position;
                float heading = self.Rotation, speed = self.Speed;
                float clearance = 100;
                for (int step = 1; step <= Mathf.CeilToInt(end * 15); step++)
                {
                    const float dt = 1f / 15;
                    // Hold this input briefly, then carry on along the turn it started.
                    if (step <= 4) heading += turn * Mathf.DegToRad(Rules.TurnDegrees) * dt;
                    float target = gear * (gear < 0 ? Rules.Reverse : Rules.Forward) * (self.Effect == Power.Boost ? Rules.BoostFactor : 1);
                    speed = Mathf.MoveToward(speed, target, (gear == 0 ? Rules.Brake : Rules.Acceleration) * dt);
                    var next = p + Vector2.Right.Rotated(heading) * speed * dt;
                    if (match.ClearLine(p, next, Rules.TankRadius)) p = next; else speed = 0;
                    float time = step * dt;
                    foreach (var flight in flights)
                    {
                        float distance = (time - flight.Time) * Rules.ShotSpeed;
                        if (distance < 0 || distance > flight.Start.DistanceTo(flight.End)) continue;
                        var shotPosition = flight.Start.MoveToward(flight.End, distance);
                        clearance = Mathf.Min(clearance, p.DistanceTo(shotPosition));
                    }
                }
                float score = Mathf.Min(clearance, radius + 5) + .012f * p.DistanceTo(enemy.Position) - .15f * Mathf.Abs(turn);
                if (score <= best) continue;
                best = score;
                candidate = Command(gear, turn, false);
            }
        return candidate;
    }

    private int AvoidLaser(int gear, int turn, bool fire)
    {
        if (gear == 0 || self.Effect is not (Power.Shield or Power.Boost) || self.EffectTime < .8f)
            return Command(gear, turn, fire);
        foreach (var laser in match.Pickups.Where(p => p.Kind == Power.Laser))
        {
            var path = self.Position + self.Facing * gear * 48;
            var closest = Geometry2D.GetClosestPointToSegment(laser.Position, self.Position, path);
            if (closest.DistanceTo(laser.Position) >= Rules.TankRadius + 11) continue;
            if (turn == 0) turn = self.Facing.Cross(laser.Position - self.Position) * gear >= 0 ? -1 : 1;
            return Command(0, turn, fire);
        }
        return Command(gear, turn, fire);
    }

    internal int Choose(float[] board, bool items)
    {
        var enemy = match.Tanks.Where(t => t != self && t.Visible).MinBy(t => t.Position.DistanceSquaredTo(self.Position));
        if (enemy == null) return Command(0, 0, false);
        var dodge = Dodge(enemy);
        if (dodge.HasValue) return dodge.Value;

        var offset = enemy.Position - self.Position;
        float distance = offset.Length();
        bool visible = board[13] > 0;
        // The useful heading sometimes keeps the hull in cover while the round bounces.
        int? bankTurn = null;
        if (!visible && distance < 325)
            for (int turn = 0; turn < 3; turn++)
            {
                int sign = turn == 2 ? -1 : turn;
                if (ShouldFire(self.Rotation + sign * Mathf.DegToRad(3), enemy))
                { bankTurn = sign; break; }
            }

        bool seek = false;
        var item = items ? match.Pickups.MinBy(p => p.Position.DistanceSquaredTo(self.Position)) : null;
        if (item != null && item.Kind != Power.Laser)
        {
            float itemDistance = item.Position.DistanceTo(self.Position);
            bool covered = !match.ClearLine(enemy.Position, item.Position) || distance > 285;
            bool replace = self.Effect == Power.None || (self.EffectTime < .8f && self.Effect is (Power.Shield or Power.Boost));
            bool room = match.ClearLine(item.Position, item.Position + Vector2.Right * 40, Rules.ShotRadius)
                   && match.ClearLine(item.Position, item.Position + Vector2.Left * 40, Rules.ShotRadius)
                   && match.ClearLine(item.Position, item.Position + Vector2.Down * 40, Rules.ShotRadius)
                   && match.ClearLine(item.Position, item.Position + Vector2.Up * 40, Rules.ShotRadius);
            seek = covered && replace && itemDistance < 135 && item.Kind switch
            {
                Power.Shield => itemDistance < 115,
                Power.Boost => room || itemDistance < 60,
                Power.Burst => room && self.InFlight <= Rules.Capacity - 3 && distance > 165 && distance < 365,
                _ => false
            };
        }
        if (bankTurn.HasValue && !seek)
            return Command(0, bankTurn.Value, board[1] < .13f && self.InFlight < Rules.Capacity);
        int target = seek ? 22 : visible ? 10 : 14;
        float angle = Mathf.Atan2(board[target + 1], board[target]);
        float turnTolerance = board[2] >= .59f ? .06f : TurnTolerance;
        int direction = Mathf.Abs(angle) > turnTolerance ? Math.Sign(angle) : 0;
        bool loaded = board[1] < .13f && self.InFlight < Rules.Capacity;
        bool fire = !seek && distance < 540 && loaded &&
                    (board[2] < .59f || Mathf.Abs(angle) < .06f) &&
                    ShouldFire(self.Rotation + direction * Mathf.DegToRad(3), enemy);
        if (visible && !seek)
        {
            float hostileAngle = Mathf.Abs(enemy.Facing.AngleTo(-offset));
            // Shoot as soon as an angle opens, and give a facing opponent room to miss.
            int gear = 0;
            if (Mathf.Abs(angle) < .60f)
            {
                if (distance < 175 && hostileAngle < .23f && board[36] > 0) gear = -1;
                else if (distance > 345 && !fire) gear = 1;
            }
            return AvoidLaser(gear, direction, fire);
        }
        int forward = Mathf.Abs(angle) < .85f ? 1 : 0;
        if (forward == 1 && board[35] == 0 && Mathf.Abs(angle) < .20f && board[36] > 0) forward = -1;
        return AvoidLaser(forward, direction, fire);
    }
}
