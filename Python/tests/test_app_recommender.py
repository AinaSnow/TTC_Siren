import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app  # noqa: E402
from ai_server import get_all_cards, get_card_star_map  # noqa: E402


class AppRecommenderRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = [
            c for c in get_all_cards()
            if c.base_up + c.base_right + c.base_down + c.base_left > 0
        ]
        cls.owned_ids = [c.card_id for c in cls.cards]
        cls.card_map = {c.card_id: c for c in cls.cards}
        cls.star_map = get_card_star_map()

    def test_reverse_chaos_recommends_low_stat_cards_for_seika(self):
        res = app.recommend_decks(
            self.owned_ids,
            [107, 106, 117, 18, 15, 14, 17],
            rules=['逆转', '混乱'],
            top_n=1,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertEqual(len(deck_ids), 5)
        avg_edge_sum = sum(
            self.card_map[cid].base_up
            + self.card_map[cid].base_right
            + self.card_map[cid].base_down
            + self.card_map[cid].base_left
            for cid in deck_ids
        ) / 5.0
        # Under Reverse, optimal decks consist of low-sum 1-star cards (average sum ~12-15),
        # never high-stat 8/8/8/8 cards (~24-30).
        self.assertLessEqual(avg_edge_sum, 16.0, f'Reverse deck too high-stat: {deck_ids} (avg={avg_edge_sum})')

    def test_ace_killer_chaos_avoids_ace_heavy_traps_for_lewena(self):
        res = app.recommend_decks(
            self.owned_ids,
            [73, 70, 74, 52, 42, 40, 41],
            rules=['王牌杀手', '混乱'],
            top_n=1,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertEqual(len(deck_ids), 5)
        # Under Ace Killer + Chaos, should prefer 9-heavy / balanced cards rather than stacking 10s.
        ten_edges = sum(
            sum(1 for v in (c.base_up, c.base_right, c.base_down, c.base_left) if v == 10)
            for c in (self.card_map[cid] for cid in deck_ids)
        )
        self.assertLessEqual(ten_edges, 1, f'Ace Killer deck carries too many 10s: {deck_ids}')

    def test_placeholder_zero_stat_cards_are_excluded(self):
        from core.card import Card
        custom_index = dict(self.card_map)
        custom_star_map = dict(self.star_map)
        custom_index[999] = Card(0, 0, 0, 0, owner=None, card_id=999, card_type=None)
        custom_star_map[999] = 0
        res = app.recommend_decks(
            self.owned_ids + [999],
            [107, 106, 117, 18, 15],
            rules=['逆转', '混乱'],
            top_n=1,
            card_index=custom_index,
            star_map=custom_star_map,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertNotIn(999, deck_ids)

    def test_patch_75x_cards_474_and_475_are_loaded_and_solvable(self):
        import ai_server
        self.assertEqual(ai_server.find_card_id_by_stats(3, 6, 6, 4), 474)
        self.assertEqual(ai_server.find_card_id_by_stats(5, 6, 6, 7), 475)
        self.assertEqual(self.star_map[474], 2)
        self.assertEqual(self.star_map[475], 3)
        self.assertEqual(ai_server.get_card_type_map()[475], '兽人')

        # Repro for NPC Chiso Ja (シーサジャ) holding and playing #475 (U5 R6 D6 L7, legacy wire swaps numL/numR).
        payload = {
            'rules': '无',
            'currentPlayer': 1,
            'myOwner': 1,
            'board': [
                {'pos': [1, 1], 'numU': 5, 'numL': 6, 'numD': 6, 'numR': 7, 'owner': 2},
            ],
            'myHand': [
                {'numU': 8, 'numL': 7, 'numD': 1, 'numR': 9, 'canUse': True, 'inHand': True},
                {'numU': 6, 'numL': 2, 'numD': 9, 'numR': 10, 'canUse': True, 'inHand': True},
                {'numU': 1, 'numL': 4, 'numD': 7, 'numR': 1, 'canUse': True, 'inHand': True},
                {'numU': 3, 'numL': 6, 'numD': 6, 'numR': 4, 'canUse': True, 'inHand': True},
                {'numU': 5, 'numL': 6, 'numD': 6, 'numR': 7, 'canUse': True, 'inHand': True},
            ],
            'oppHand': [
                {'numU': 5, 'numL': 6, 'numD': 6, 'numR': 7, 'canUse': False, 'inHand': False},
                {'numU': 0, 'numL': 0, 'numD': 0, 'numR': 0, 'canUse': True, 'inHand': True},
                {'numU': 0, 'numL': 0, 'numD': 0, 'numR': 0, 'canUse': True, 'inHand': True},
                {'numU': 8, 'numL': 7, 'numD': 1, 'numR': 9, 'canUse': True, 'inHand': True},
                {'numU': 6, 'numL': 2, 'numD': 9, 'numR': 10, 'canUse': True, 'inHand': True},
            ],
            'maxTime': 0.5,
        }
        prev = os.environ.get('TTC_CS_ENGINE')
        os.environ['TTC_CS_ENGINE'] = 'off'
        try:
            resp = ai_server.app.test_client().post('/ai_move', json=payload)
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            body = resp.get_json()
            self.assertIn('pos', body)
            self.assertIn('card_id', body)
        finally:
            if prev is None:
                os.environ.pop('TTC_CS_ENGINE', None)
            else:
                os.environ['TTC_CS_ENGINE'] = prev


if __name__ == '__main__':
    unittest.main()
