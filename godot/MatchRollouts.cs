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
    // MatchController runs Tank.Move once per physics tick, 60 of them per second.
    private const float PhysicsStep = 1f / 60f;
    private const int ThreatBounces = 3;
    private const float BounceGap = .02f;
    // Rollout sampling temperature; argmax selection in evaluation is unaffected.
    private const float SamplingTemperature = .35f;

    // Each entry is the traced polyline of one shell with cumulative arc length, so a position at
    // a given future time is known and can be compared against the hull at that same time.
    private readonly List<List<(Vector2 Point, float Arc)>> shellTracks = new();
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

    // Ray-traces every shell in flight, including wall bounces, and stores its path with cumulative
    // arc length so later samples can ask where that shell is at a given future time. Returns
    // whether any path sweeps the hull where it stands now, which decides if evasion runs at all.
    private bool TraceShells()
    {
        shellTracks.Clear();
        bool threatened = false;
        float clearance = rules.TankRadius + rules.ShotRadius + 4f;
        var space = match.GetWorld2D().DirectSpaceState;
        foreach (var shot in match.Shots)
        {
            float reach = Mathf.Min(ThreatHorizon, shot.Life) * rules.ShotSpeed;
            if (reach <= 1f) continue;
            if (shot.Position.DistanceTo(self.Position) > reach + clearance) continue;
            var track = new List<(Vector2 Point, float Arc)> { (shot.Position, 0f) };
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
                track.Add((end, track[^1].Arc + length));
                // A shell that already passed the hull stays harmless unless a bounce brings it back.
                if (bounce > 0 || direction.Dot(self.Position - origin) > 0f)
                {
                    var closest = Geometry2D.GetClosestPointToSegment(self.Position, origin, end);
                    if (closest.DistanceTo(self.Position) < clearance) threatened = true;
                }
                if (hit.Count == 0) break;
                Vector2 normal = hit["normal"].AsVector2().Normalized();
                direction = direction.Bounce(normal).Normalized();
                remaining -= length;
                origin = end + normal * BounceGap;
            }
            if (track.Count > 1) shellTracks.Add(track);
        }
        return threatened;
    }

    // Position of one shell after travelling the given arc length, as a distance to the point.
    // Past the traced end the shell is out of reach of this horizon, so it stops constraining.
    private float TrackDistance(List<(Vector2 Point, float Arc)> track, float travelled, Vector2 point)
    {
        if (travelled > track[^1].Arc) return float.PositiveInfinity;
        for (int index = 1; index < track.Count; index++)
        {
            if (travelled > track[index].Arc) continue;
            var from = track[index - 1];
            var to = track[index];
            float span = to.Arc - from.Arc;
            float portion = span <= .0001f ? 1f : (travelled - from.Arc) / span;
            return point.DistanceTo(from.Point.Lerp(to.Point, portion));
        }
        return point.DistanceTo(track[^1].Point);
    }

    // Replays Tank.Move for one candidate command at the engine's physics step and reports the
    // closest the hull ever gets to a shell at the same moment in time. Wall contact mirrors
    // Tank.Move: blocked travel is discarded.
    private float SimulateClearance(int drive, int turn, int steps, out bool blocked)
    {
        blocked = false;
        float rotation = self.Rotation;
        float speed = self.Speed;
        Vector2 position = self.Position;
        float clearance = float.PositiveInfinity;
        for (int step = 1; step <= steps; step++)
        {
            rotation += turn * Mathf.DegToRad(rules.TurnDegrees) * PhysicsStep;
            float target = drive * (drive >= 0 ? rules.Forward : rules.Reverse);
            speed = Mathf.MoveToward(
                speed, target, (target == 0f ? rules.Brake : rules.Acceleration) * PhysicsStep);
            Vector2 next = position + Vector2.Right.Rotated(rotation) * speed * PhysicsStep;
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
            float time = step * PhysicsStep;
            foreach (var track in shellTracks)
                clearance = Mathf.Min(clearance, TrackDistance(track, time * rules.ShotSpeed, position));
        }
        return clearance;
    }

    private bool TryEvade(out int drive, out int turn)
    {
        drive = turn = 0;
        if (!TraceShells()) return false;
        int steps = Mathf.Max(1, Mathf.CeilToInt(ThreatHorizon / PhysicsStep));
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
        if (job.Mode == "ppo" || job.Mode == "dagger")
        {
            // Sampling at temperature 1 turns the imitation policy into a random walk: on the same
            // warm weights it wins 3/96 against the easy bot, against 38/96 for argmax. The scale
            // below keeps exploration without destroying the rollout it is meant to improve.
            float max = logits.Max() / SamplingTemperature;
            var weights = logits.Select(x => System.Math.Exp(x / SamplingTemperature - max)).ToArray();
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
