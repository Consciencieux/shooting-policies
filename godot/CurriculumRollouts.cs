using Godot;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

public sealed record CurriculumJob(string Output, string Mode, string Model, string Opponent,
    string Rival, string Drill, int Seed, int Matches, int Goal, int Seconds,
    bool Items, bool Pair, int MaxRounds);

public partial class CurriculumRollouts : Node
{
    private CurriculumJob job = null!;
    private MatchController match = null!;
    private MatchRules rules = null!;
    private Tank self = null!, enemy = null!;
    private Coach coach = null!;
    private Random random = null!;
    private PolicyModel? learner, opponent;
    private BinaryWriter? samples;
    private readonly List<(float[] Board, int Action, float Reward)> trajectory = new();
    private readonly List<object> results = new();
    private int number, round, seat, wins, losses, draws, selfHits, muzzleSelfHits;
    private int reflectedSelfHits, reflectedEliminations, drillRounds, drillPassed;
    private int startTick, playingTicks, capacityPenaltyCount;
    private int lowSpeedNoThreatTicks, maxLowSpeedNoThreatTicks, dormancyPenaltyFrames;
    private int[] pickups = new int[5], uses = new int[5];
    private bool[] hadItem = new bool[5];
    private bool ended, prepared, settled, hasFired, selfDeathByOwnBullet, dodgeSurvived;
    private string drillPattern = "";
    private readonly Bindings bindings = new();

    private bool IsDodge => job.Drill == "dodge";

    public override void _Ready()
    {
        try
        {
            job = JsonSerializer.Deserialize<CurriculumJob>(File.ReadAllText(OS.GetCmdlineUserArgs().Single()))!;
            bindings.Apply();
            if (job.Model != "") learner = new PolicyModel(File.ReadAllBytes(job.Model));
            if (job.Opponent != "") opponent = new PolicyModel(File.ReadAllBytes(job.Opponent));
            if (job.Mode != "eval") samples = new BinaryWriter(File.Create(job.Output + ".bin"));
            rules = GD.Load<MatchRules>("res://resources/MatchRules.tres");
            Setup();
        }
        catch (Exception e) { Fail(e); }
    }

    private void Setup()
    {
        int seed = job.Seed + (job.Pair ? number / 2 : number);
        seat = number % 2;
        random = new Random(seed ^ 0x41c926);
        match = new MatchController
        {
            Config = new([new(0, Source.Bot, 0, 2), new(1, Source.Bot, 0, 2)],
                seed % 3, 20, job.Goal, job.Seconds, seed, job.Items),
            Rules = rules,
            Inputs = bindings,
            Sound = _ => { },
            ReduceMotion = true
        };
        wins = losses = draws = selfHits = muzzleSelfHits = reflectedSelfHits = reflectedEliminations = 0;
        drillRounds = drillPassed = 0;
        capacityPenaltyCount = 0;
        maxLowSpeedNoThreatTicks = dormancyPenaltyFrames = 0;
        pickups = new int[5];
        uses = new int[5];
        hadItem = new bool[5];
        ended = prepared = settled = false;
        AddChild(match);
        match.PickedUp += (tank, item) => { if (tank == self) pickups[(int)item]++; };
        match.PowerConsumed += (tank, item) => { if (tank == self) uses[(int)item]++; };
        match.PracticeHit += OnHit;
        match.Changed += Advance;
        Attach();
    }

    private void Attach()
    {
        round = match.State.Number;
        self = match.Tanks[seat];
        enemy = match.Tanks[1 - seat];
        coach = new Coach(match, self);
        playingTicks = 0;
        startTick = -1;
        lowSpeedNoThreatTicks = 0;
        prepared = settled = hasFired = selfDeathByOwnBullet = dodgeSurvived = false;
        drillPattern = "";
        self.Driver = new PolicyDriver(new BoardObservation(match, self), Choose);
        if (job.Rival == "hard") return;
        var rivalCoach = new Coach(match, enemy);
        enemy.Driver = new PolicyDriver(new BoardObservation(match, enemy), board =>
        {
            if (IsDodge || job.Rival == "idle") return Coach.Command(0, 0, false);
            if (opponent != null) return PolicyDriver.Greedy(opponent.Predict(board));
            if (job.Rival == "coach") return rivalCoach.Choose(board, job.Items);
            if (job.Rival == "guard") return Coach.Guard(board);
            if (job.Rival == "ambush") return rivalCoach.Ambush(board, self);
            int action = Coach.Guard(board);
            int gear = board[13] > 0 && board[12] < .16f && board[36] > 0 ? -1 : 0;
            return action + gear * 6;
        });
    }

    private void PrepareDrill()
    {
        if (!IsDodge) return;
        match.SuppressPracticeSpawns();
        int pattern = ((match.Config.Seed % 5) + 5) % 5;
        if (pattern == 1)
        {
            if (TryPrepareBankedShot()) return;
            PrepareReturn();
            drillPattern = "own-return";
            return;
        }
        if (pattern == 4)
        {
            PrepareReturn();
            drillPattern = "own-return";
            return;
        }
        var maze = match.Field.Layout;
        var cells = Enumerable.Range(0, maze.Count).OrderBy(_ => random.Next());
        var axes = new[] { Vector2.Right, Vector2.Down, Vector2.Left, Vector2.Up };
        foreach (int id in cells)
        {
            var center = maze.Center(id);
            foreach (var facing in axes.OrderBy(_ => random.Next()))
            {
                float distance = random.Next(147, 222);
                var opponentPosition = center + facing * distance;
                if (!match.ClearLine(center, opponentPosition, rules.TankRadius)) continue;
                var side = facing.Orthogonal();
                if (!match.ClearLine(center, center + side * 33, rules.TankRadius) &&
                    !match.ClearLine(center, center - side * 33, rules.TankRadius)) continue;

                self.Position = center;
                self.Rotation = facing.Angle() + Mathf.DegToRad(random.Next(-95, 96));
                enemy.Position = opponentPosition;
                enemy.Rotation = (-facing).Angle();
                Vector2 muzzle = enemy.Position - facing * rules.Muzzle;
                Vector2 incoming = -facing;
                match.AddPracticeShot(enemy, muzzle, incoming);
                if (pattern == 2)
                {
                    var cross = side;
                    const float crossDistance = 122;
                    if (!match.ClearLine(center, center + cross * crossDistance, rules.ShotRadius))
                        cross = -cross;
                    if (match.ClearLine(center, center + cross * crossDistance, rules.ShotRadius))
                        match.AddPracticeShot(enemy, center + cross * crossDistance, -cross);
                    drillPattern = "cross";
                }
                else if (pattern == 3)
                {
                    foreach (float angle in new[] { -.5f, 0f, .5f })
                        if (angle != 0)
                            match.AddPracticeShot(enemy, muzzle, incoming.Rotated(angle));
                    drillPattern = "scatter";
                }
                else
                {
                    drillPattern = "direct";
                }
                startTick = playingTicks;
                drillRounds++;
                return;
            }
        }
        throw new InvalidOperationException("No reachable lane for the mixed dodge drill");
    }

    private bool TryPrepareBankedShot()
    {
        var maze = match.Field.Layout;
        var space = match.GetWorld2D().DirectSpaceState;
        var targets = Enumerable.Range(0, maze.Count).OrderBy(_ => random.Next()).Take(6);
        var sources = Enumerable.Range(0, maze.Count).OrderBy(_ => random.Next()).Take(18).ToArray();
        foreach (int targetId in targets)
        {
            var target = maze.Center(targetId);
            self.Position = target;
            self.Rotation = Mathf.DegToRad(random.Next(360));
            foreach (int sourceId in sources)
            {
                var source = maze.Center(sourceId);
                if (source.DistanceTo(target) < 155 || source.DistanceTo(target) > 500) continue;
                foreach (int turn in Enumerable.Range(0, 48).OrderBy(_ => random.Next()))
                {
                    Vector2 direction = Vector2.Right.Rotated(turn * Mathf.Tau / 48);
                    using var query = PhysicsRayQueryParameters2D.Create(source, source + direction * 1200, 1);
                    var wall = space.IntersectRay(query);
                    if (wall.Count == 0) continue;
                    Vector2 normal = wall["normal"].AsVector2();
                    Vector2 hit = wall["position"].AsVector2();
                    Vector2 reflected = direction.Bounce(normal).Normalized();
                    Vector2 toTarget = target - hit;
                    float along = toTarget.Dot(reflected);
                    float miss = Mathf.Abs(toTarget.Cross(reflected));
                    if (along < 60 || along > 520 || miss > rules.TankRadius + rules.ShotRadius) continue;
                    if (!match.ClearLine(hit + reflected * .2f, target, rules.ShotRadius)) continue;

                    Vector2 shooter = source - direction * rules.Muzzle;
                    if (shooter.DistanceTo(target) < rules.TankRadius * 2 ||
                        !match.ClearLine(shooter, source, rules.TankRadius)) continue;
                    enemy.Position = shooter;
                    enemy.Rotation = direction.Angle();
                    match.AddPracticeShot(enemy, source, direction);
                    startTick = playingTicks;
                    drillPattern = "banked";
                    drillRounds++;
                    return true;
                }
            }
        }
        return false;
    }

    private void PrepareReturn()
    {
        var maze = match.Field.Layout;
        var axes = new[] { Vector2.Right, Vector2.Down, Vector2.Left, Vector2.Up };
        foreach (int id in Enumerable.Range(0, maze.Count).OrderBy(_ => random.Next()))
        {
            foreach (var direction in axes.OrderBy(_ => random.Next()))
            {
                var center = maze.Center(id) - direction * random.Next(40, 111);
                var spawn = center + direction * (rules.Muzzle + 2);
                if (!match.ClearLine(center, spawn, rules.TankRadius) ||
                    !match.ClearLine(spawn, center + direction * 99, rules.ShotRadius) ||
                    match.ClearLine(spawn, center + direction * 158, rules.ShotRadius)) continue;
                var side = direction.Orthogonal();
                if (!match.ClearLine(center, center + side * 39, rules.TankRadius) &&
                    !match.ClearLine(center, center - side * 39, rules.TankRadius)) continue;
                self.Position = center;
                self.Rotation = direction.Angle() + Mathf.DegToRad(random.Next(-160, 161));
                int far = Enumerable.Range(0, maze.Count).MaxBy(k => center.DistanceSquaredTo(maze.Center(k)));
                enemy.Position = maze.Center(far);
                match.AddPracticeShot(self, spawn, direction);
                startTick = playingTicks;
                drillRounds++;
                return;
            }
        }
        throw new InvalidOperationException("No reachable escape beside a self-return lane");
    }

    private int CoachChoice(float[] board) => IsDodge ? coach.Choose(board, job.Items) & ~1 : coach.Choose(board, job.Items);

    private int Choose(float[] board)
    {
        int action;
        if (learner == null)
        {
            action = CoachChoice(board);
        }
        else
        {
            var logits = learner.Predict(board);
            action = PolicyDriver.Greedy(logits);
            if (job.Mode == "ppo")
            {
                float max = logits.Max();
                var weights = logits.Select(x => System.Math.Exp(x - max)).ToArray();
                double draw = random.NextDouble() * weights.Sum();
                for (int i = 0; i < weights.Length; i++)
                    if ((draw -= weights[i]) <= 0) { action = i; break; }
            }
        }
        int label = job.Mode == "dagger" ? CoachChoice(board) : action;
        float reward = 0;
        if (!IsDodge && job.Mode == "ppo")
        {
            bool enemyShotNearby = match.Shots.Any(shot =>
                shot.OwnerTank == enemy && shot.GlobalPosition.DistanceTo(self.GlobalPosition) <= 160f);
            if (Mathf.Abs(self.Speed) < 15f && !enemyShotNearby)
            {
                lowSpeedNoThreatTicks++;
                maxLowSpeedNoThreatTicks = Math.Max(maxLowSpeedNoThreatTicks, lowSpeedNoThreatTicks);
            }
            else
            {
                lowSpeedNoThreatTicks = 0;
            }

            if (lowSpeedNoThreatTicks > 30 && dormancyPenaltyFrames < 60)
            {
                reward -= .005f;
                dormancyPenaltyFrames++;
            }

            if (action % 2 == 1 && self.InFlight >= rules.Capacity - 2 && board[1] < .06f && capacityPenaltyCount < 6)
            {
                reward -= .02f;
                capacityPenaltyCount++;
            }
        }
        else if (IsDodge && job.Mode == "ppo" && action % 2 == 1 && capacityPenaltyCount < 6)
        {
            reward -= .10f;
            capacityPenaltyCount++;
        }
        if (samples != null) trajectory.Add(((float[])board.Clone(), label, reward));
        return job.Mode == "dagger" && random.NextDouble() < .18 ? label : action;
    }

    private void OnHit(Tank target, Projectile shot)
    {
        if (target != self || shot.OwnerTank != self) return;
        selfHits++;
        if (shot.PracticeBounces > 0) reflectedSelfHits++;
        else if (rules.ShotLife - shot.Life < .025f) muzzleSelfHits++;
        if (self.Effect != Power.Shield)
        {
            selfDeathByOwnBullet = true;
            if (shot.PracticeBounces > 0) reflectedEliminations++;
        }
    }

    private void Advance()
    {
        try
        {
            if (ended) return;
            if (round != match.State.Number) Attach();
            if (match.State.Phase == Phase.Playing)
            {
                if (!prepared) { prepared = true; PrepareDrill(); }
                playingTicks++;
                if (self.Effect != Power.None) hadItem[(int)self.Effect] = true;
                if (IsDodge && startTick >= 0 && playingTicks - startTick == 60 && self.Visible)
                {
                    drillPassed++;
                    dodgeSurvived = true;
                    if (job.Mode == "ppo" && trajectory.Count > 0)
                    {
                        var last = trajectory[^1];
                        trajectory[^1] = (last.Board, last.Action, last.Reward + .5f);
                    }
                }
                hasFired |= self.InFlight > 0;
            }
            if (match.State.Phase != Phase.Resolving || settled) return;
            settled = true;
            int winner = match.State.Winner;
            int result = winner < 0 ? 0 : winner == seat ? 1 : -1;
            if (result > 0) wins++; else if (result < 0) losses++; else draws++;

            float outcome = IsDodge ? (result < 0 || !dodgeSurvived ? -1f : 1f)
                : result > 0 ? 1f : result < 0 ? -1f : 0f;
            if (job.Mode == "ppo" && !IsDodge && result == 0) outcome = -.80f;
            if (job.Mode == "ppo" && result < 0 && selfDeathByOwnBullet) outcome -= .10f;
            if (samples != null)
                for (int i = 0; i < trajectory.Count; i++)
                {
                    var step = trajectory[i];
                    bool terminal = i == trajectory.Count - 1;
                    samples.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(step.Board.AsSpan()));
                    samples.Write(step.Action);
                    samples.Write(step.Reward + (terminal ? outcome : 0f));
                    samples.Write(terminal ? 1 : 0);
                }
            trajectory.Clear();
            if (match.State.Scores.Max() < job.Goal && round < job.MaxRounds) return;
            ended = true;
            results.Add(new
            {
                seed = match.Config.Seed,
                seat,
                wins,
                losses,
                draws,
                result = match.State.Scores.Max() < job.Goal ? 0 : match.State.Scores[seat] >= job.Goal ? 1 : -1,
                pickups,
                uses,
                selfHits,
                muzzleSelfHits,
                reflectedSelfHits,
                reflectedEliminations,
                hadItem,
                hasFired,
                drillRounds,
                drillPassed,
                drillPattern,
                maxLowSpeedNoThreatTicks,
                dormancyPenaltyFrames
            });
            Callable.From(Next).CallDeferred();
        }
        catch (Exception e) { Fail(e); }
    }

    private void Next()
    {
        match.Changed -= Advance;
        RemoveChild(match);
        match.QueueFree();
        number++;
        File.WriteAllText(job.Output + ".progress", $"{number}/{job.Matches}");
        if (number < job.Matches) { Setup(); return; }
        samples?.Dispose();
        samples = null;
        string resultPath = job.Output + ".json";
        File.WriteAllText(resultPath + ".tmp", JsonSerializer.Serialize(results));
        File.Move(resultPath + ".tmp", resultPath, true);
        Finish();
    }

    private async void Finish()
    {
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        learner?.Dispose();
        learner = null;
        opponent?.Dispose();
        opponent = null;
        GetTree().Quit();
    }

    private void Fail(Exception error) { GD.PushError(error.ToString()); GetTree().Quit(1); }
    public override void _ExitTree() { samples?.Dispose(); learner?.Dispose(); opponent?.Dispose(); }
}
