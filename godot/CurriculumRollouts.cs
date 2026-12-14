using Godot;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

public sealed record CurriculumJob(string Output, string Mode, string Model, string Opponent,
    string Rival, string Drill, int Seed, int Matches, int Goal, int Seconds,
    bool Items, bool Pair, int MaxRounds, string Trial = "policy");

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
    private readonly List<(float[] Board, int Action)> trajectory = new();
    private readonly List<object> results = new();
    private readonly HashSet<ulong> burstShots = new(), sideShots = new();
    private int number, round, seat, wins, losses, draws, selfHits, burstSelfHits, burstHits;
    private int sideHits, sideSelfHits;
    private int[] pickups = new int[5], uses = new int[5];
    private bool[] hadItem = new bool[5];
    private bool ended, prepared, settled;
    private int drillRounds, drillPassed;
    private int startTick, playingTicks;
    private bool hasFired;
    private Vector2? practicePickup;
    private int firstBurstTick;
    private readonly Bindings bindings = new();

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
            Config = new([new(0, Source.Bot, 0, 2), new(1, Source.Bot, 0, 2)], seed % 3, 20, job.Goal, job.Seconds, seed, job.Items),
            Rules = rules,
            Inputs = bindings,
            Sound = _ => { },
            ReduceMotion = true
        };
        wins = losses = draws = selfHits = burstHits = burstSelfHits = sideHits = sideSelfHits = drillRounds = drillPassed = 0;
        pickups = new int[5]; uses = new int[5]; hadItem = new bool[5];
        ended = prepared = settled = false;
        AddChild(match);
        match.PickedUp += (tank, item) => { if (tank == self) pickups[(int)item]++; };
        match.PowerConsumed += (tank, item) =>
        {
            if (tank != self) return;
            uses[(int)item]++;
            if (item != Power.Burst) return;
            if (firstBurstTick < 0) firstBurstTick = playingTicks;
            foreach (var shot in match.Shots.Where(s => s.OwnerTank == self && s.Life == rules.ShotLife))
            {
                burstShots.Add(shot.GetInstanceId());
                if (Mathf.Abs(self.Facing.AngleTo(shot.Direction)) > .25f) sideShots.Add(shot.GetInstanceId());
            }
        };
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
        burstShots.Clear(); sideShots.Clear();
        playingTicks = 0; startTick = -1;
        prepared = settled = hasFired = false;
        practicePickup = null;
        firstBurstTick = -1;
        self.Driver = new PolicyDriver(new BoardObservation(match, self), Choose);
        if (job.Rival == "hard") return;
        var rivalCoach = new Coach(match, enemy);
        enemy.Driver = new PolicyDriver(new BoardObservation(match, enemy), board =>
        {
            if (job.Drill == "dodge" || job.Rival == "idle") return Coach.Command(0, 0, false);
            if (opponent != null) return PolicyDriver.Greedy(opponent.Predict(board));
            if (job.Rival == "coach") return rivalCoach.Choose(board, job.Items);
            if (job.Rival == "guard") return Coach.Guard(board);
            int action = Coach.Guard(board);
            int gear = board[13] > 0 && board[12] < .16f && board[36] > 0 ? -1 : 0;
            return action + gear * 6;
        });
    }

    private void PrepareDrill()
    {
        if (job.Drill == "match") return;
        match.SuppressPracticeSpawns();
        var maze = match.Field.Layout;
        var cells = Enumerable.Range(0, maze.Count).OrderBy(_ => random.Next());
        float cell = rules.CellSize;
        var axes = new[] { Vector2.Right, Vector2.Down, Vector2.Left, Vector2.Up };
        foreach (int id in cells)
        {
            var center = maze.Center(id);
            foreach (var facing in axes.OrderBy(_ => random.Next()))
            {
                float distance = job.Drill == "dodge" ? random.Next(147, 222) : random.Next(100, 206);
                var opponentPosition = center + facing * distance;
                if (!match.ClearLine(center, opponentPosition, rules.TankRadius)) continue;
                var side = facing.Orthogonal();
                if (!match.ClearLine(center, center + side * 33, rules.TankRadius) &&
                   !match.ClearLine(center, center - side * 33, rules.TankRadius)) continue;
                self.Position = center;
                self.Rotation = facing.Angle() + Mathf.DegToRad(random.Next(-95, 96));
                enemy.Position = opponentPosition;
                enemy.Rotation = (-facing).Angle();
                if (job.Drill == "dodge")
                {
                    // One incoming shot, sometimes with a crossing shot or a spread.
                    var origin = enemy.Position - facing * rules.Muzzle;
                    match.AddPracticeShot(enemy, origin, -facing);
                    if (job.Trial != "single" && number % 3 == 1)
                        foreach (float angle in new[] { -.5f, .5f })
                            match.AddPracticeShot(enemy, origin, (-facing).Rotated(angle));
                    if (job.Trial != "single" && number % 3 == 0 && match.ClearLine(center, center + side * 152, rules.ShotRadius))
                        match.AddPracticeShot(enemy, center + side * 152, -side);
                    startTick = playingTicks;
                }
                if (job.Drill == "burst-fire") self.Equip(Power.Burst);
                if (job.Drill == "burst-pick")
                {
                    var direction = number % 2 == 0 ? side : -side;
                    var point = center + direction * random.Next(38, 77);
                    if (match.ClearLine(center, point, rules.TankRadius))
                    {
                        match.AddPracticeItem(Power.Burst, point);
                        practicePickup = point;
                    }
                }
                drillRounds++;
                return;
            }
        }
    }

    private int Choose(float[] board)
    {
        int action;
        if (learner == null)
        {
            bool seek = job.Items && (job.Trial != "pass" || playingTicks > 66);
            action = coach.Choose(board, seek);
            if (job.Trial == "take" && practicePickup is Vector2 point && playingTicks <= 66 && self.Effect != Power.Burst)
            {
                float angle = self.Facing.AngleTo(point - self.Position);
                action = Coach.Command(Mathf.Abs(angle) < .85f ? 1 : 0, Mathf.Abs(angle) > .105f ? Math.Sign(angle) : 0, false);
            }
            if (job.Trial == "now" && playingTicks <= 4 && self.Effect == Power.Burst) action |= 1;
            if (job.Trial == "wait" && playingTicks <= 16) action &= ~1;
        }
        else
        {
            var logits = learner.Predict(board);
            action = PolicyDriver.Greedy(logits);
            if (job.Mode == "ppo")
            {
                float max = logits.Max();
                var weights = logits.Select(x => Math.Exp(x - max)).ToArray();
                double draw = random.NextDouble() * weights.Sum();
                for (int i = 0; i < weights.Length; i++)
                    if ((draw -= weights[i]) <= 0) { action = i; break; }
            }
        }
        int label = job.Mode == "dagger" ? coach.Choose(board, job.Items) : action;
        int executed = job.Mode == "dagger" && random.NextDouble() < .18 ? label : action;
        if (job.Drill == "dodge")
        {
            // Disable the actuator, but retain the sampled action for PPO's likelihood.
            executed &= ~1;
            if (job.Mode != "ppo") label &= ~1;
        }
        if (samples != null) trajectory.Add(((float[])board.Clone(), label));
        return executed;
    }

    private void OnHit(Tank target, Projectile shot)
    {
        if (shot.OwnerTank != self) return;
        var id = shot.GetInstanceId();
        if (target == self) { selfHits++; if (burstShots.Contains(id)) burstSelfHits++; if (sideShots.Contains(id)) sideSelfHits++; }
        else { if (burstShots.Contains(id)) burstHits++; if (sideShots.Contains(id)) sideHits++; }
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
                if (job.Drill == "dodge" && startTick >= 0 && playingTicks - startTick == 60 && self.Visible) drillPassed++;
                hasFired |= self.InFlight > 0;
            }
            if (match.State.Phase != Phase.Resolving || settled) return;
            settled = true;
            int winner = match.State.Winner;
            int reward = winner < 0 ? 0 : winner == seat ? 1 : -1;
            if (reward > 0) wins++; else if (reward < 0) losses++; else draws++;
            if (job.Drill == "dodge")
            {
                if (startTick < 0) throw new InvalidOperationException("Missing dodge setup");
                if (!self.Visible) drillPassed = 0;
                reward = drillPassed > 0 ? 1 : -1;
            }
            if (samples != null)
                for (int i = 0; i < trajectory.Count; i++)
                {
                    var step = trajectory[i];
                    bool terminal = i == trajectory.Count - 1;
                    samples.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(step.Board.AsSpan()));
                    samples.Write(step.Action);
                    samples.Write(terminal ? reward : 0);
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
                burstHits,
                burstSelfHits,
                sideHits,
                sideSelfHits,
                hadItem,
                hasFired,
                drillRounds,
                drillPassed,
                offered = practicePickup.HasValue,
                firstBurstTick
            });
            Callable.From(Next).CallDeferred();
        }
        catch (Exception e) { Fail(e); }
    }

    private void Next()
    {
        match.Changed -= Advance;
        RemoveChild(match); match.QueueFree();
        number++;
        File.WriteAllText(job.Output + ".progress", $"{number}/{job.Matches}");
        if (number < job.Matches) { Setup(); return; }
        samples?.Dispose(); samples = null;
        string resultPath = job.Output + ".json";
        File.WriteAllText(resultPath + ".tmp", JsonSerializer.Serialize(results));
        File.Move(resultPath + ".tmp", resultPath, true);
        Finish();
    }
    private async void Finish()
    {
        // Let deferred scene frees finish before shutting down the native engine.
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        learner?.Dispose(); learner = null;
        opponent?.Dispose(); opponent = null;
        GetTree().Quit();
    }
    private void Fail(Exception error) { GD.PushError(error.ToString()); GetTree().Quit(1); }
    public override void _ExitTree() { samples?.Dispose(); learner?.Dispose(); opponent?.Dispose(); }
}
