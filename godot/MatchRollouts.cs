using Godot;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

public sealed record MatchJob(
    string Output,
    string Mode,
    string Model,
    string Opponent,
    int Difficulty,
    int Seed,
    int Matches,
    int Goal,
    int Seconds,
    bool Items,
    bool Pair,
    int MaxRounds
);

public partial class MatchRollouts : Node
{
    // A shell is only worth evading when its future path can reach the hull inside this window.
    private const float ThreatHorizon = .85f;
    // Must match MatchController's per-decision interval: 4 physics ticks at 60 Hz.
    private const float DecisionStep = 4f / 60f;
    private const int ThreatBounces = 3;
    private const float BounceGap = .02f;

    private readonly List<(Vector2 Start, Vector2 End)> threatPath = new();
    private readonly List<(int Drive, int Turn)> maneuvers = new()
    {
        (1, 0), (1, -1), (1, 1),
        (-1, 0), (-1, -1), (-1, 1),
        (0, 0), (0, -1), (0, 1),
    };

    private MatchJob job = null!;
    private MatchController match = null!;
    private MatchRules rules = null!;
    private Tank self = null!, enemy = null!;
    private Random random = null!;
    private PolicyModel learner = null!;
    private PolicyModel? opponent;
    private BinaryWriter? samples;
    private readonly List<(float[] Board, int Action, float Reward)> trajectory = new();
    private readonly List<object> results = new();
    private readonly Bindings bindings = new();

    private int number, round, seat, wins, losses, draws;
    private int[] pickups = new int[5], uses = new int[5];
    private bool ended, settled;

    public override void _Ready()
    {
        try
        {
            job = JsonSerializer.Deserialize<MatchJob>(File.ReadAllText(OS.GetCmdlineUserArgs().Single()))!;
            bindings.Apply();
            if (job.Mode != "demo")
                learner = new PolicyModel(File.ReadAllBytes(job.Model));
            if (job.Opponent != "")
                opponent = new PolicyModel(File.ReadAllBytes(job.Opponent));
            if (job.Mode != "eval")
                samples = new BinaryWriter(File.Create(job.Output + ".bin"));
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
            Config = new(
                [new(0, Source.Bot, 0, job.Difficulty), new(1, Source.Bot, 0, job.Difficulty)],
                seed % 3, 20, job.Goal, job.Seconds, seed, job.Items
            ),
            Rules = rules,
            Inputs = bindings,
            Sound = _ => { },
            ReduceMotion = true,
        };
        wins = losses = draws = 0;
        pickups = new int[5];
        uses = new int[5];
        ended = settled = false;
        AddChild(match);
        match.PickedUp += (tank, item) => { if (tank == self) pickups[(int)item]++; };
        match.PowerConsumed += (tank, item) => { if (tank == self) uses[(int)item]++; };
        match.Changed += Advance;
        Attach();
    }

    private void Attach()
    {
        round = match.State.Number;
        self = match.Tanks[seat];
        enemy = match.Tanks[1 - seat];
        settled = false;
        self.Driver = new PolicyDriver(new BoardObservation(match, self), Choose);
        if (opponent != null)
            enemy.Driver = new PolicyDriver(
                new BoardObservation(match, enemy),
                board => PolicyDriver.Greedy(opponent.Predict(board))
            );
    }

    // Demonstration labels for the warm start; mirrors Tank-Trouble/training/Rollouts.cs.
    private int Demonstrate(float[] b)
    {
        bool seek = b[25] > 0 && b[4] > 0 && (b[13] == 0 || b[20] < .12f) && b[24] < .55f;
        bool engage = !seek && b[13] > 0;
        int target = seek ? 22 : engage ? 10 : 14;
        float angle = Mathf.Atan2(b[target + 1], b[target]);
        int turn = Mathf.Abs(angle) > .095f ? Math.Sign(angle) : 0;
        int drive = Mathf.Abs(angle) < .76f ? 1 : 0;
        if (TryEvade(out int evadeDrive, out int evadeTurn))
        {
            drive = evadeDrive;
            turn = evadeTurn;
        }
        bool fire = b[1] < .13f && b[2] < 1 && (b[34] > 0 || b[13] > 0 && b[10] > .99f);
        return ((drive + 1) * 3 + turn + 1) * 2 + (fire ? 1 : 0);
    }

    // Ray-traces every shell in flight, including wall bounces, and returns whether any future
    // path sweeps the hull inside ThreatHorizon. Fills threatPath with the traced segments.
    private bool TraceThreats()
    {
        threatPath.Clear();
        float clearance = rules.TankRadius + rules.ShotRadius + 4f;
        var space = match.GetWorld2D().DirectSpaceState;
        foreach (var shot in match.Shots)
        {
            float reach = Mathf.Min(ThreatHorizon, shot.Life) * rules.ShotSpeed;
            if (reach <= 1f) continue;
            if (shot.Position.DistanceTo(self.Position) > reach + clearance) continue;
            Vector2 origin = shot.Position;
            Vector2 direction = shot.Direction;
            float remaining = reach;
            for (int bounce = 0; bounce <= ThreatBounces && remaining > 1f; bounce++)
            {
                var hit = space.IntersectRay(
                    PhysicsRayQueryParameters2D.Create(origin, origin + direction * remaining, 1));
                Vector2 end = hit.Count > 0 ? hit["position"].AsVector2() : origin + direction * remaining;
                float length = origin.DistanceTo(end);
                if (length < 1f) break;
                // A shell that already passed the hull stays harmless unless a bounce brings it back.
                if (bounce > 0 || direction.Dot(self.Position - origin) > 0f)
                {
                    threatPath.Add((origin, end));
                    var closest = Geometry2D.GetClosestPointToSegment(self.Position, origin, end);
                    if (closest.DistanceTo(self.Position) < clearance) return true;
                }
                if (hit.Count == 0) break;
                Vector2 normal = hit["normal"].AsVector2().Normalized();
                direction = direction.Bounce(normal).Normalized();
                remaining -= length;
                origin = end + normal * BounceGap;
            }
        }
        return false;
    }

    private float PathDistance(Vector2 point)
    {
        float best = float.PositiveInfinity;
        foreach (var (start, end) in threatPath)
            best = Mathf.Min(best, Geometry2D.GetClosestPointToSegment(point, start, end).DistanceTo(point));
        return best;
    }

    // Replays Tank.Move for one candidate command and reports the smallest distance the hull keeps
    // from the traced shell path. Wall contact mirrors Tank.Move: blocked travel is discarded.
    private float SimulateClearance(int drive, int turn, int steps, out bool blocked)
    {
        blocked = false;
        float rotation = self.Rotation;
        float speed = self.Speed;
        Vector2 position = self.Position;
        float clearance = float.PositiveInfinity;
        for (int step = 0; step < steps; step++)
        {
            rotation += turn * Mathf.DegToRad(rules.TurnDegrees) * DecisionStep;
            float target = drive * (drive >= 0 ? rules.Forward : rules.Reverse);
            speed = Mathf.MoveToward(
                speed, target, (target == 0f ? rules.Brake : rules.Acceleration) * DecisionStep);
            Vector2 next = position + Vector2.Right.Rotated(rotation) * speed * DecisionStep;
            if (!next.IsEqualApprox(position))
            {
                if (!match.ClearLine(position, next, rules.TankRadius))
                {
                    speed = 0f;
                    blocked = true;
                }
                else
                {
                    position = next;
                }
            }
            clearance = Mathf.Min(clearance, PathDistance(position));
        }
        return clearance;
    }

    private bool TryEvade(out int drive, out int turn)
    {
        drive = turn = 0;
        if (!TraceThreats()) return false;
        int steps = Mathf.Max(1, Mathf.CeilToInt(ThreatHorizon / DecisionStep));
        float best = float.NegativeInfinity;
        foreach (var (candidateDrive, candidateTurn) in maneuvers)
        {
            float score = SimulateClearance(candidateDrive, candidateTurn, steps, out bool blocked);
            if (blocked) score -= 1000f;
            if (score > best)
            {
                best = score;
                drive = candidateDrive;
                turn = candidateTurn;
            }
        }
        return true;
    }

    private int Choose(float[] board)
    {
        if (job.Mode == "demo")
        {
            int demonstration = Demonstrate(board);
            if (samples != null) trajectory.Add(((float[])board.Clone(), demonstration, 0f));
            return demonstration;
        }

        float[] logits = learner.Predict(board);
        int action = PolicyDriver.Greedy(logits);
        if (job.Mode == "ppo")
        {
            float max = logits.Max();
            var weights = logits.Select(x => System.Math.Exp(x - max)).ToArray();
            double draw = random.NextDouble() * weights.Sum();
            for (int i = 0; i < weights.Length; i++)
            {
                if ((draw -= weights[i]) <= 0)
                {
                    action = i;
                    break;
                }
            }
        }

        int label = action;
        if (job.Mode == "dagger")
        {
            label = Demonstrate(board);
            if (random.NextDouble() < 0.2) action = label;
        }

        if (samples != null)
            trajectory.Add(((float[])board.Clone(), label, 0f));
        return action;
    }

    private void Advance()
    {
        try
        {
            if (ended) return;
            if (round != match.State.Number) Attach();
            if (match.State.Phase != Phase.Resolving || settled) return;
            settled = true;

            int winner = match.State.Winner;
            int result = winner < 0 ? 0 : winner == seat ? 1 : -1;
            if (result > 0) wins++;
            else if (result < 0) losses++;
            else draws++;

            // Timeout/draw is penalized equally with loss (-1.0) to eliminate stalling.
            float outcome = result > 0 ? 1.0f : -1.0f;
            if (samples != null)
            {
                for (int i = 0; i < trajectory.Count; i++)
                {
                    var step = trajectory[i];
                    bool terminal = i == trajectory.Count - 1;
                    samples.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(step.Board.AsSpan()));
                    samples.Write(step.Action);
                    samples.Write(step.Reward + (terminal ? outcome : 0f));
                    samples.Write(terminal ? 1 : 0);
                }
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
        if (number < job.Matches)
        {
            Setup();
            return;
        }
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
        opponent?.Dispose();
        opponent = null;
        GetTree().Quit();
    }

    private void Fail(Exception error)
    {
        GD.PushError(error.ToString());
        GetTree().Quit(1);
    }

    public override void _ExitTree()
    {
        samples?.Dispose();
        learner?.Dispose();
        opponent?.Dispose();
    }
}
