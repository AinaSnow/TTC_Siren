using System.Diagnostics;
using TTC.Siren.Core;

namespace TTC.Siren.Search;

/// <summary>
/// Perfect-information PvP tie-breaker: when all opponent cards are known and the full game tree has already been solved
/// to terminal Win / Draw / Loss, multiple moves often share the exact same minimax outcome (for example, 15 drawing moves
/// on Ply 2 under All Open + Plus). Against human opponents, those moves are far from equal:
/// <list type="bullet">
/// <item>Strict floor: NEVER downgrades a proven Win to a Draw or a Draw to a Loss.</item>
/// <item>Trap complexity: among moves tied at the best exact outcome, prefers the move where the largest fraction of the
/// opponent's legal replies blunder into a strictly better exact outcome for the AI (e.g. Draw -&gt; forced AI Win),
/// with an extra bonus when greedy capturing replies blunder.</item>
/// <item>Avoid obvious equalizers: penalizes leaving the opponent an obvious multi-flip / Plus / Same safe reply
/// (<c>flips &gt;= 2</c>), steering the human's only safe replies toward quiet non-capturing moves.</item>
/// </list>
/// Uses 3-value WDL alpha-beta (<c>-1, 0, +1</c>) on the caller's existing Zobrist transposition table (zero steady-state
/// allocation) and honours a hard wall-clock deadline.
/// </summary>
public static class PvpTrapSelector
{
    public readonly record struct TrapChoice(
        Move Move,
        int ExactOutcome,
        int TiedMoveCount,
        int OpponentReplyCount,
        int BlunderReplies,
        int GreedyBlunderReplies,
        int ObviousSafeReplies,
        double TrapScore,
        bool Refined);

    public static TrapChoice Refine(
        GameState g,
        CardDb db,
        FastTranspositionTable tt,
        int aiPlayer,
        Move fallbackMove,
        int expectedOutcome,
        double timeBudgetSeconds)
    {
        if (g.IsChaosOnly || g.IsGameOver)
            return new TrapChoice(fallbackMove, expectedOutcome, 1, 0, 0, 0, 0, 0.0, false);

        Span<Move> rootBuf = stackalloc Move[GameState.MaxMoves];
        int rootCount = g.GenerateMoves(rootBuf);
        if (rootCount <= 1)
            return new TrapChoice(fallbackMove, expectedOutcome, rootCount, 0, 0, 0, 0, 0.0, false);

        // Order root moves by heuristic so strong moves populate the TT first.
        var eval = new Evaluator(g, db);
        var rootMoves = rootBuf[..rootCount].ToArray();
        var rootScores = new double[rootCount];
        for (int i = 0; i < rootCount; i++)
            rootScores[i] = eval.EvaluateMove(rootMoves[i], null, false);
        for (int i = 1; i < rootCount; i++)
        {
            double k = rootScores[i];
            Move m = rootMoves[i];
            int j = i - 1;
            while (j >= 0 && rootScores[j] < k)
            {
                rootScores[j + 1] = rootScores[j];
                rootMoves[j + 1] = rootMoves[j];
                j--;
            }
            rootScores[j + 1] = k;
            rootMoves[j + 1] = m;
        }

        // Start a fresh WDL generation on the shared TT (O(1), zero allocation).
        tt.NewGeneration(new SearchContext(g, aiPlayer, EvalMode.ExactCardDifference));
        long deadline = double.IsPositiveInfinity(timeBudgetSeconds)
            ? long.MaxValue
            : Stopwatch.GetTimestamp() + (long)(Math.Max(0.0, timeBudgetSeconds) * Stopwatch.Frequency);
        bool timed = deadline != long.MaxValue;
        var ctx = new WdlContext(g, tt, aiPlayer, timed, deadline);

        int rootUndo = g.UndoDepth;
        try
        {
            // Step 1: exact WDL for every legal root move; keep only moves achieving the true best outcome.
            int bestOutcome = -2;
            var tiedMoves = new List<Move>(rootCount);
            for (int i = 0; i < rootCount; i++)
            {
                if (ctx.IsExpired()) break;
                Move m = rootMoves[i];
                g.MakeMove(m);
                int v = ctx.Search(alpha: -1, beta: 1, maximizing: false);
                g.UndoMove();
                if (ctx.Stopped) break;

                if (v > bestOutcome)
                {
                    bestOutcome = v;
                    tiedMoves.Clear();
                    tiedMoves.Add(m);
                }
                else if (v == bestOutcome)
                {
                    tiedMoves.Add(m);
                }
            }

            if (ctx.Stopped || tiedMoves.Count == 0)
                return new TrapChoice(fallbackMove, expectedOutcome, 0, 0, 0, 0, 0, 0.0, false);

            if (tiedMoves.Count == 1)
                return new TrapChoice(tiedMoves[0], bestOutcome, 1, 0, 0, 0, 0, 0.0, true);

            // Step 2: evaluate human-opponent trap complexity for every move tied at bestOutcome.
            Move bestMove = tiedMoves[0];
            double bestTrapScore = double.NegativeInfinity;
            int bestReplies = 0, bestBlunders = 0, bestGreedy = 0, bestObviousSafe = 0, bestMaxSafeFlips = int.MaxValue;
            bool anyEvaluated = false;

            Span<Move> replyBuf = stackalloc Move[GameState.MaxMoves];
            foreach (var m in tiedMoves)
            {
                if (ctx.IsExpired()) break;

                g.MakeMove(m);
                if (g.IsGameOver)
                {
                    g.UndoMove();
                    if (!anyEvaluated)
                    {
                        bestMove = m;
                        bestTrapScore = 0.0;
                        anyEvaluated = true;
                    }
                    continue;
                }

                g.CountCards(out int redBefore, out int blueBefore);
                int oppBefore = aiPlayer == 0 ? blueBefore : redBefore;
                int replyCount = g.GenerateMoves(replyBuf);
                var replies = replyBuf[..replyCount].ToArray();

                int blunders = 0;
                int greedyBlunders = 0;
                int obviousMultiFlipSafe = 0;
                int maxSafeFlips = 0;
                bool moveCompleted = true;

                for (int r = 0; r < replyCount; r++)
                {
                    if (ctx.IsExpired()) { moveCompleted = false; break; }

                    g.MakeMove(replies[r]);
                    g.CountCards(out int redAfter, out int blueAfter);
                    int oppAfter = aiPlayer == 0 ? blueAfter : redAfter;
                    // Opponent placed 1 card from hand (total count unchanged unless cards flipped).
                    int flips = Math.Max(0, oppAfter - oppBefore);

                    int rv = ctx.Search(alpha: -1, beta: 1, maximizing: true);
                    g.UndoMove();
                    if (ctx.Stopped) { moveCompleted = false; break; }

                    if (rv > bestOutcome)
                    {
                        blunders++;
                        if (flips >= 1) greedyBlunders++;
                    }
                    else
                    {
                        if (flips >= 2) obviousMultiFlipSafe++;
                        if (flips > maxSafeFlips) maxSafeFlips = flips;
                    }
                }

                g.UndoMove();
                if (!moveCompleted || replyCount == 0) break;

                double blunderRate = (double)blunders / replyCount;
                double greedyRate = (double)greedyBlunders / replyCount;
                double obviousSafePenalty = obviousMultiFlipSafe > 0 ? 0.12 : (maxSafeFlips >= 1 ? 0.03 : 0.0);
                double trapScore = blunderRate + 0.15 * greedyRate - obviousSafePenalty;

                bool better = !anyEvaluated
                    || trapScore > bestTrapScore + 1e-9
                    || (Math.Abs(trapScore - bestTrapScore) <= 1e-9 && (
                        blunders > bestBlunders
                        || (blunders == bestBlunders && maxSafeFlips < bestMaxSafeFlips)));

                if (better)
                {
                    anyEvaluated = true;
                    bestMove = m;
                    bestTrapScore = trapScore;
                    bestReplies = replyCount;
                    bestBlunders = blunders;
                    bestGreedy = greedyBlunders;
                    bestObviousSafe = obviousMultiFlipSafe;
                    bestMaxSafeFlips = maxSafeFlips;
                }
            }

            return new TrapChoice(
                anyEvaluated ? bestMove : tiedMoves[0],
                bestOutcome,
                tiedMoves.Count,
                bestReplies,
                bestBlunders,
                bestGreedy,
                bestObviousSafe,
                anyEvaluated ? bestTrapScore : 0.0,
                true);
        }
        finally
        {
            while (g.UndoDepth > rootUndo) g.UndoMove();
        }
    }

    private struct WdlContext
    {
        private readonly GameState _g;
        private readonly FastTranspositionTable _tt;
        private readonly int _ai;
        private readonly bool _timed;
        private readonly long _deadline;
        private long _nodes;
        public bool Stopped;

        public WdlContext(GameState g, FastTranspositionTable tt, int ai, bool timed, long deadline)
        {
            _g = g;
            _tt = tt;
            _ai = ai;
            _timed = timed;
            _deadline = deadline;
            _nodes = 0;
            Stopped = false;
        }

        public bool IsExpired()
        {
            if (Stopped) return true;
            if (_timed && Stopwatch.GetTimestamp() > _deadline) Stopped = true;
            return Stopped;
        }

        private bool CheckStop()
        {
            if (Stopped) return true;
            if (_timed && ((++_nodes) & 2047) == 0 && Stopwatch.GetTimestamp() > _deadline) Stopped = true;
            return Stopped;
        }

        private int TerminalWdl()
        {
            _g.CountCards(out int red, out int blue);
            int diff = _ai == 0 ? red - blue : blue - red;
            return diff > 0 ? 1 : diff < 0 ? -1 : 0;
        }

        public int Search(int alpha, int beta, bool maximizing)
        {
            if (CheckStop()) return 0;
            var g = _g;
            if (g.IsGameOver) return TerminalWdl();

            int depth = g.AvailableCellCount;
            ulong key = g.ZobristHash;
            int ttInst = -1, ttCell = 0;
            if (_tt.TryGet(key, out var hit))
            {
                ttInst = hit.BestInstance;
                ttCell = hit.BestCell;
                if (hit.Depth >= depth)
                {
                    int s = (int)hit.Score;
                    if (hit.Bound == Bound.Exact ||
                        (hit.Bound == Bound.Lower && s >= beta) ||
                        (hit.Bound == Bound.Upper && s <= alpha))
                        return s;
                }
            }

            Span<Move> moves = stackalloc Move[GameState.MaxMoves];
            int n = g.GenerateMoves(moves);
            if (n == 0) return TerminalWdl();

            // Put stored TT move first for fast alpha-beta cutoffs.
            if (ttInst >= 0)
            {
                for (int i = 0; i < n; i++)
                {
                    if (moves[i].Inst == ttInst && moves[i].Cell == ttCell)
                    {
                        Move first = moves[i];
                        moves[i] = moves[0];
                        moves[0] = first;
                        break;
                    }
                }
            }

            int alphaIn = alpha, betaIn = beta;
            int bestInst = moves[0].Inst, bestCell = moves[0].Cell;
            int best = maximizing ? -2 : 2;

            for (int i = 0; i < n; i++)
            {
                g.MakeMove(moves[i]);
                int v = Search(alpha, beta, !maximizing);
                g.UndoMove();
                if (Stopped) return 0;

                if (maximizing)
                {
                    if (v > best) { best = v; bestInst = moves[i].Inst; bestCell = moves[i].Cell; }
                    if (best > alpha) alpha = best;
                    if (alpha >= beta) break;
                }
                else
                {
                    if (v < best) { best = v; bestInst = moves[i].Inst; bestCell = moves[i].Cell; }
                    if (best < beta) beta = best;
                    if (alpha >= beta) break;
                }
            }

            if (!Stopped)
            {
                Bound bound = best <= alphaIn ? Bound.Upper : best >= betaIn ? Bound.Lower : Bound.Exact;
                _tt.Store(key, depth, best, bound, bestInst, bestCell);
            }
            return best;
        }
    }
}
