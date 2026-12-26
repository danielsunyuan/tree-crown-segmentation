import json
import sqlite3
import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from shapely.geometry import box
from crown_pipeline.geometry import Grid
from crown_pipeline.store import Store, RunLock


def candidate(cid, tile, geom, score=.9):
    return dict(candidate_id=cid, source_tile=tile, confidence=score,
                geometry=geom, owned=True, clipped_edges=[], area_edge=False)


class PipelineTests(unittest.TestCase):
    def test_tile_transaction_rolls_back_on_bad_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Store(Path(tmp)/'state.sqlite',{},1) as s:
                with self.assertRaises(ValueError):
                    s.commit_tile(0,[candidate('good',0,box(1,1,9,9)),candidate('bad',1,box(1,1,9,9))],.1)
                self.assertEqual(s.count('candidates'),0)
                self.assertEqual(s.completed(),set())

    def test_small_grid_and_tie(self):
        g = Grid(100, 80, 1024, 512)
        self.assertEqual(list(g.windows()), [(0, 0, 100, 80)])
        self.assertEqual(g.owner(99, 79), 0)
        g = Grid(2048, 1024, 1024, 512)
        self.assertEqual(g.owner(768, 512), 0)
        self.assertEqual(g.owner(768.01, 512), 1)
        self.assertEqual(sum(box(*g.cell(i)).area for i in range(len(g))), 2048*1024)

    def test_ownership_matches_bruteforce(self):
        import random
        g = Grid(10669, 6669, 1024, 512)
        windows = list(g.windows())
        for _ in range(1000):
            x, y = random.random()*g.width, random.random()*g.height
            expected = min(( ((x-(a+c)/2)**2+(y-(b+d)/2)**2, i)
                            for i,(a,b,c,d) in enumerate(windows) if a<=x<=c and b<=y<=d))[1]
            self.assertEqual(g.owner(x,y), expected)

    def test_resume_corruption_and_original_tile_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'state.sqlite'
            with Store(p, {'version':1}, 2) as s:
                # A suppresses B, which contributes tile 1. C is also tile 1:
                # exemption must compare A's original tile, not contributors.
                s.commit_tile(0, [candidate('A',0,box(0,0,10,10),.99)], .1)
                s.commit_tile(1, [candidate('B',1,box(0,0,10,10),.98), candidate('C',1,box(0,0,10,10),.97)], .1)
                s.stitch(.5)
                self.assertEqual(s.count('kept'),1)
                self.assertEqual(s.count('suppression'),2)
            with Store(p, {'version':1}, 2) as s:
                self.assertEqual(s.completed(), {0,1})
            with self.assertRaises(ValueError):
                Store(p, {'version':2}, 2)
            con=sqlite3.connect(p); con.execute("UPDATE candidates SET score=.1 WHERE cid='A'"); con.commit(); con.close()
            with self.assertRaises(ValueError):
                Store(p, {'version':1}, 2)

    def test_same_tile_preserved_empty_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Store(Path(tmp)/'state.sqlite', {}, 2) as s:
                s.commit_tile(0, [], .1)
            with Store(Path(tmp)/'state.sqlite', {}, 2) as s:
                self.assertEqual(s.completed(), {0})
                s.commit_tile(1,[candidate('A',1,box(1,1,9,9)),candidate('B',1,box(1,1,9,9))],.1)
                s.stitch(.5)
                self.assertEqual(s.count('kept'),2)

    def test_lock_does_not_steal_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            with RunLock(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with RunLock(Path(tmp)): pass
                result=subprocess.run([sys.executable,'-c',"from pathlib import Path; from crown_pipeline.store import RunLock; import sys;\nwith RunLock(Path(sys.argv[1])): pass",tmp],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('locked',result.stderr)
            with RunLock(Path(tmp)): pass
            self.assertTrue((Path(tmp)/'run.lock').exists())

    def test_suppression_lookup_is_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with Store(Path(tmp)/'state.sqlite',{},1) as s:
                plan=s.db.execute('EXPLAIN QUERY PLAN SELECT id FROM suppression WHERE kept_id=?',(1,)).fetchall()
                self.assertTrue(any('suppression_kept' in row[-1] for row in plan),plan)

    def test_kernel_releases_lock_after_killed_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc=subprocess.Popen([sys.executable,'-c',"from pathlib import Path; from crown_pipeline.store import RunLock; import sys,time;\nwith RunLock(Path(sys.argv[1])):\n print('ready',flush=True)\n time.sleep(60)",tmp],stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(),'ready')
                with self.assertRaises(RuntimeError):
                    with RunLock(Path(tmp)): pass
                proc.kill(); proc.wait(timeout=5)
                with RunLock(Path(tmp)): pass
            finally:
                if proc.poll() is None: proc.kill(); proc.wait(timeout=5)
                proc.stdout.close()


if __name__ == '__main__': unittest.main()
