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

    private int number, round, seat, wins, losses, draws, decisionCount;
    private int[] pickups = new int[5], uses = new int[5];
    private bool ended, settled;
    private Vector2 anchorPos;
    private float prevPathDist = -1f;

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
        decisionCount = 0;
        anchorPos = self.Position;
        prevPathDist = -1f;
        self.Driver = new PolicyDriver(new BoardObservation(match, self), Choose);
        if (opponent != null)
            enemy.Driver = new PolicyDriver(
                new BoardObservation(match, enemy),
                board => PolicyDriver.Greedy(opponent.Predict(board))
            );
    }

    // Demonstration labels for the warm start; mirrors Tank-Trouble/training/Rollouts.cs.
    private static int Demonstrate(float[] b)
    {
        bool seek = b[25] > 0 && b[4] > 0 && (b[13] == 0 || b[20] < .12f) && b[24] < .55f;
        bool engage = !seek && b[13] > 0;
        int target = seek ? 22 : engage ? 10 : 14;
        float angle = Mathf.Atan2(b[target + 1], b[target]);
        int turn = Mathf.Abs(angle) > .095f ? Math.Sign(angle) : 0;
        int drive = Mathf.Abs(angle) < .76f ? 1 : 0;
        if (engage && b[12] < .31f) drive = 0;
        if (b[30] > 0 && b[33] < .85f)
        {
            int escape = b[31] >= 0 ? 1 : -1;
            if ((escape > 0 ? b[35] : b[36]) > 0) drive = escape;
        }
        bool fire = b[1] < .13f && b[2] < 1 && (b[34] > 0 || b[13] > 0 && b[10] > .99f);
        return ((drive + 1) * 3 + turn + 1) * 2 + (fire ? 1 : 0);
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

        float reward = 0f;
        if (job.Mode == "ppo")
        {
            decisionCount++;
            // Anti-camping: check real net displacement every 2 seconds (30 decisions at 15 Hz).
            if (decisionCount % 30 == 0)
            {
                if (self.Position.DistanceTo(anchorPos) < 40f)
                    reward -= 0.08f;
                anchorPos = self.Position;
            }
            // Out-of-sight maze approach shaping so random-init policies find enemies without Coach.
            bool enemyPresent = board[17] > 0.5f;
            bool enemyVisible = board[13] > 0.5f;
            float currPathDist = board[16];
            if (enemyPresent && !enemyVisible)
            {
                if (prevPathDist >= 0f)
                    reward += Mathf.Clamp((prevPathDist - currPathDist) * 0.15f, -0.02f, 0.02f);
                prevPathDist = currPathDist;
            }
            else
            {
                prevPathDist = -1f;
            }
        }
        if (samples != null)
            trajectory.Add(((float[])board.Clone(), label, reward));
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
