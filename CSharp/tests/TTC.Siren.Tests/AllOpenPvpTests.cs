using System.Diagnostics;
using TTC.Siren.Core;
using TTC.Siren.Search;
using Xunit;

namespace TTC.Siren.Tests;

/// <summary>
/// Regression tests for All Open + Plus PvP:
/// 1. Terminal Win &gt; Draw &gt; Loss scoring in FastSearcher/CompatSearcher (never lets placementEdgeScore turn a Draw into a Loss).
/// 2. All-open exact EndgameRobust never lets CornerSafetyRisk overturn a proven Win into a Draw.
/// 3. PvpTrapSelector picks the sharpest human-trap move among equal exact-outcome moves within milliseconds.
/// </summary>
public sealed class AllOpenPvpTests
{
    private static readonly CardDb Db = CardDb.LoadFromRepository(AppContext.BaseDirectory);

    private static CardSnapshot C(int u, int r, int d, int l, byte owner, int id, string? type = null) =>
        new()
        {
            Id = id,
            Owner = owner,
            Type = type,
            CanUse = true,
            Base = new[] { (byte)u, (byte)r, (byte)d, (byte)l },
            Display = new[] { (byte)u, (byte)r, (byte)d, (byte)l },
        };

    private static CardSnapshot CardFromDb(int id, byte owner)
    {
        var def = Db.Get(id);
        return C(def.Up, def.Right, def.Down, def.Left, owner, id, CardTypes.NameOf(def.TypeId));
    }

    private static GameState BuildMatchState(params (int CardId, int Row, int Col)[] movesPlayed)
    {
        // Exact hands from live All Open + Plus PvP match (Blue = Basilico Pizza first, Red = Lilac Hare second).
        var snap = new StateSnapshot { Rules = RuleSet.Plus, Current = 1 };
        foreach (int id in new[] { 292, 267, 383, 335, 238 }) snap.Hands[0].Add(CardFromDb(id, OwnerId.Red));
        foreach (int id in new[] { 247, 72, 59, 363, 117 }) snap.Hands[1].Add(CardFromDb(id, OwnerId.Blue));

        var g = GameState.FromSnapshot(snap);
        foreach (var (cid, r, c) in movesPlayed)
        {
            int p = g.CurrentPlayer;
            int inst = -1;
            for (int slot = 0; slot < g.HandCount(p); slot++)
            {
                int candidate = g.HandInstance(p, slot);
                if (g.InstanceId(candidate) == cid) { inst = candidate; break; }
            }
            Assert.True(inst >= 0, $"Card #{cid} not found in player {p}'s hand");
            g.MakeMove(new Move(inst, r * 3 + c));
        }
        return g;
    }

    [Fact]
    public void Ply2_all_open_plus_fast_search_never_picks_forced_loss_335_center()
    {
        var g = BuildMatchState((363, 0, 0));
        var tt = new FastTranspositionTable(1 << 20);
        var searcher = new FastSearcher(g, Db, tt);
        var res = searcher.RunIterativeDeepening(10, aggressive: false, new SearchLimits(10.0));

        Assert.True(res.HasMove);
        // Exact value on Ply 2 is Draw (0.0); previously D-007 heuristic picked #335@(1,1) which is a forced Loss (-1020)!
        Assert.Equal(0.0, res.Score);
        int playedId = g.InstanceId(res.BestInstance);
        Assert.False(playedId == 335 && res.BestCell == 4, "Must not pick forced-loss #335@(1,1)");
    }

    [Fact]
    public void Ply2_pvp_trap_selector_picks_highest_blunder_rate_draw_move_quickly()
    {
        var g = BuildMatchState((363, 0, 0));
        var tt = new FastTranspositionTable(1 << 20);
        var fallback = new Move(g.HandInstance(0, 0), 4);

        var sw = Stopwatch.StartNew();
        var choice = PvpTrapSelector.Refine(g, Db, tt, aiPlayer: 0, fallback, expectedOutcome: 0, timeBudgetSeconds: 5.0);
        sw.Stop();

        Assert.True(choice.Refined);
        Assert.Equal(0, choice.ExactOutcome);
        Assert.Equal(15, choice.TiedMoveCount);
        Assert.Equal(28, choice.OpponentReplyCount);
        // #238@(2,2) has the highest opponent blunder rate (11/28 = 39%) among all 15 drawing moves!
        Assert.Equal(238, g.InstanceId(choice.Move.Inst));
        Assert.Equal(8, choice.Move.Cell);
        Assert.Equal(11, choice.BlunderReplies);
        Assert.True(sw.Elapsed.TotalSeconds < 2.0, $"Expected fast WDL trap refinement, took {sw.Elapsed.TotalSeconds:F2}s");
    }

    [Fact]
    public void Ply4_pvp_trap_selector_avoids_obvious_plus_combo_safe_reply()
    {
        var g = BuildMatchState((363, 0, 0), (335, 1, 1), (117, 0, 1));
        var tt = new FastTranspositionTable(1 << 20);
        var fallback = new Move(g.HandInstance(0, 0), 2);

        var choice = PvpTrapSelector.Refine(g, Db, tt, aiPlayer: 0, fallback, expectedOutcome: 0, timeBudgetSeconds: 5.0);

        Assert.True(choice.Refined);
        Assert.Equal(0, choice.ExactOutcome);
        Assert.Equal(4, choice.TiedMoveCount);
        // #238@(0,2) has 10/15 (67%) opponent blunders AND zero multi-flip safe replies (all 5 safe replies are quiet 0-flip moves),
        // beating #267@(0,2) which hands Blue the obvious 2-card Plus+Combo safe reply #247@(1,2).
        Assert.Equal(238, g.InstanceId(choice.Move.Inst));
        Assert.Equal(2, choice.Move.Cell);
        Assert.Equal(0, choice.ObviousSafeReplies);
    }

    [Fact]
    public void All_open_exact_endgame_never_lets_corner_risk_overturn_proven_win_into_draw()
    {
        var snap = new StateSnapshot { Rules = RuleSet.None, Current = 0 };
        snap.Board[1] = C(9, 9, 9, 1, OwnerId.Blue, 10); // weak L=1
        snap.Board[2] = C(9, 9, 9, 9, OwnerId.Red, 11);
        snap.Board[3] = C(1, 9, 9, 9, OwnerId.Blue, 12); // weak U=1
        snap.Board[4] = C(9, 9, 9, 9, OwnerId.Red, 13);
        snap.Board[5] = C(9, 9, 9, 9, OwnerId.Blue, 14);
        snap.Board[6] = C(9, 9, 9, 9, OwnerId.Red, 15);
        snap.Board[7] = C(9, 9, 9, 9, OwnerId.Blue, 16);

        // Card #20 has weak exposed edges (R=2, D=2) -> huge CornerSafetyRisk at cell 0, BUT captures cells 1 & 3 for a guaranteed 6-4 WIN!
        // Card #21 has safe edges (U=9, L=9) -> 0 CornerSafetyRisk at cell 8, captures nothing -> 5-5 DRAW!
        snap.Hands[0].Add(C(1, 2, 2, 1, OwnerId.Red, 20));
        snap.Hands[0].Add(C(9, 1, 1, 9, OwnerId.Red, 21));
        snap.Hands[1].Add(C(1, 1, 1, 1, OwnerId.Blue, 22));

        var g = GameState.FromSnapshot(snap);
        var sel = EndgameRobust.Select(Db, g, new[] { g }, aiPlayer: 0, aggressive: false);

        Assert.True(sel.HasBest);
        Assert.Equal(20, sel.BestKey.CardId);
        Assert.Equal(0, sel.BestKey.Row);
        Assert.Equal(0, sel.BestKey.Col);
    }
}
