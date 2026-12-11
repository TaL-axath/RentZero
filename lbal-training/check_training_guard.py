"""Tests focus on decision boundaries, seed pairing and safe branch recovery."""
import copy
from pathlib import Path
import tempfile
import unittest
from training_guard import observe, paired, verdict, write, read, digest, promote_development
from guard_supervisor import resolve_review


class GuardTests(unittest.TestCase):
    def state(self):
        return dict(baseline={'development_score': .538}, drop_threshold=.03,
                    patience=3, bad_streak=0, last_seen_update=0, next_review_update=0)

    def test_streak_reset_duplicate_and_cooldown(self):
        s = self.state()
        for u in (50, 100):
            s, r = observe(s, u, .47, 'a.pt')
            self.assertIsNone(r)
        unchanged, r = observe(s, 100, .47, 'a.pt')
        self.assertEqual(unchanged, s)
        s, _ = observe(s, 150, .514, 'a.pt')
        self.assertEqual(s['bad_streak'], 0)
        for u in (200, 250, 300):
            s, r = observe(s, u, .47, 'a.pt')
        self.assertEqual(r['reason'], 'regression')
        s.pop('request'); s['next_review_update'] = 500
        s, r = observe(s, 350, .40, 'a.pt')
        self.assertIsNone(r)
        s, r = observe(s, 500, .40, 'a.pt')
        self.assertEqual(r['reason'], 'regression')

    def test_threshold_and_promotion(self):
        s, r = observe(self.state(), 50, .508, 'a.pt')
        self.assertEqual(s['bad_streak'], 0)
        s, r = observe(s, 100, .55, 'a.pt')
        self.assertIsNone(r)
        s, r = observe(s, 150, .54, 'a.pt')
        self.assertIsNone(r)

    def test_pairing_and_decisions(self):
        a = {str(i): int(i < 300) for i in range(500)}
        b = {str(i): int(i < 200) for i in range(500)}
        self.assertEqual(verdict(paired(a, b), 'promotion'), 'promote')
        self.assertEqual(verdict(paired(b, a), 'regression'), 'rollback')
        self.assertEqual(verdict(paired(a, a), 'regression'), 'inconclusive')
        near = {str(i): int(i < 299) for i in range(500)}
        self.assertEqual(verdict(paired(near, a), 'regression'), 'inconclusive')
        with self.assertRaises(ValueError):
            paired({'1': 1}, {'2': 1})
        large = paired({str(i): 1 for i in range(1500)}, {str(i): 0 for i in range(1500)})
        self.assertEqual(verdict(large, 'promotion'), 'promote')

    def test_rollback_preserves_archive_and_stops_second_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / 'runs' / 'original'; run.mkdir(parents=True)
            anchor = root / 'baseline.pt'; anchor.write_bytes(b'model-and-optimizer')
            write(run / 'config.json', {'seed': 17, 'learning_rate': 2e-5})
            write(run / 'status.json', {'state': 'review_pending', 'update': 6200})
            archive = run / 'metrics.jsonl'; archive.write_text('keep-history')
            s = dict(active_run=str(run), baseline=dict(checkpoint=str(anchor), sha256=digest(anchor), update=5350),
                     request=dict(serial=1, update=6200, development_score=.47), cooldown_updates=200)
            s, proceed = resolve_review(root, s, 'rollback', {'difference': -.08})
            self.assertTrue(proceed)
            child = Path(s['active_run'])
            self.assertEqual(digest(child / 'initial.pt'), digest(anchor))
            self.assertEqual(read(child / 'config.json')['learning_rate'], 2e-5)
            self.assertNotEqual(read(child / 'config.json')['seed'], 17)
            self.assertEqual(archive.read_text(), 'keep-history')
            self.assertEqual(s['next_review_update'], 5550)
            s['request'] = dict(serial=2, update=5600, development_score=.46)
            s, proceed = resolve_review(root, s, 'rollback', {'difference': -.09})
            self.assertFalse(proceed)
            self.assertEqual(s['phase'], 'needs_diagnosis')

    def test_promotion_is_immutable_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); run = root / 'run'; run.mkdir()
            candidate = run / 'candidate.pt'; candidate.write_bytes(b'new-checkpoint')
            s = dict(active_run=str(run), baseline={'development_score': .538}, cooldown_updates=200)
            s = promote_development(s, root, candidate, 6000, .54)
            self.assertEqual(s['baseline']['development_score'], .54)
            self.assertIsNone(s['baseline']['fresh_score'])
            self.assertEqual(s['baseline']['sha256'], digest(candidate))
            self.assertNotEqual(s['baseline']['checkpoint'], str(candidate))
            same = promote_development(s, root, candidate, 6050, .54)
            self.assertEqual(same['baseline']['update'], 6000)
            same = promote_development(s, root, candidate, 6100, .52)
            self.assertEqual(same['baseline']['update'], 6000)


if __name__ == '__main__':
    unittest.main()
