using Godot;

public partial class Projectile
{
    internal int PracticeBounces { get; set; }
}

public partial class MatchController
{
    internal void AddPracticeShot(Tank owner, Vector2 origin, Vector2 direction)
    {
        var shot = ShotScene.Instantiate<Projectile>();
        shot.OwnerTank = owner;
        shot.Position = origin;
        shot.Direction = direction;
        shot.Life = Rules.ShotLife;
        world.AddChild(shot);
        Shots.Add(shot);
    }

    internal void AddPracticeItem(Power kind, Vector2 position)
    {
        var item = ItemScene.Instantiate<PowerUp>();
        item.Kind = kind;
        item.Life = Rules.PickupLife;
        item.Position = position;
        item.ZIndex = 2;
        world.AddChild(item);
        pickups.Add(item);
    }

    internal void SuppressPracticeSpawns() => untilPickup = 1000;

    internal event System.Action<Tank, Projectile>? PracticeHit;
    internal void RecordPracticeHit(Tank tank, Projectile shot) => PracticeHit?.Invoke(tank, shot);
}
