import hashlib
import json
import os
import socket
import sqlite3
import time
import uuid
from pathlib import Path
from shapely import wkb


def canonical(obj): return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)


class RunLock:
    def __init__(self,root):
        self.path=Path(root)/'run.lock'; self.token=uuid.uuid4().hex; self.file=None
    def __enter__(self):
        # Persistent inode: never unlink/replace this file, which would let another
        # process lock a new inode while the first process still owns the old one.
        import fcntl
        self.file=self.path.open('a+')
        try:
            try: fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e: raise RuntimeError('Run directory is locked by another process') from e
            self.file.seek(0); content=self.file.read()
            if content:
                try:
                    old=json.loads(content)
                    if old['host']!=socket.gethostname(): raise RuntimeError('Remote-host lock metadata; inspect manually')
                    if old.get('kind')!='flock': raise RuntimeError('Legacy lock metadata; inspect manually')
                except (ValueError,KeyError) as e: raise RuntimeError('Malformed lock metadata; inspect manually') from e
            payload={'kind':'flock','host':socket.gethostname(),'pid':os.getpid(),'token':self.token,'created':time.time()}
            self.file.seek(0); self.file.truncate(); json.dump(payload,self.file)
            self.file.flush(); os.fsync(self.file.fileno()); return self
        except BaseException:
            self.file.close(); self.file=None; raise
    def __exit__(self,*args):
        if self.file is not None: self.file.close(); self.file=None


class Store:
    SCHEMA=2
    def __init__(self,path,identity,total_tiles):
        self.path=Path(path); self.total_tiles=total_tiles
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.execute('PRAGMA synchronous=FULL')
        try:
            exists=self.db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
            if not exists:
                if self.db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]: raise ValueError('Unknown database schema')
                self.db.executescript('''
                CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE tiles(tile INTEGER PRIMARY KEY,seconds REAL NOT NULL,n INTEGER NOT NULL,digest TEXT NOT NULL);
                CREATE TABLE candidates(id INTEGER PRIMARY KEY,cid TEXT UNIQUE NOT NULL,tile INTEGER NOT NULL,score REAL NOT NULL,geom BLOB NOT NULL,owned INTEGER NOT NULL,props TEXT NOT NULL);
                CREATE INDEX candidate_tile ON candidates(tile);
                CREATE INDEX candidate_priority ON candidates(owned,score DESC,cid);
                CREATE TABLE kept(id INTEGER PRIMARY KEY,rank INTEGER UNIQUE NOT NULL);
                CREATE TABLE suppression(id INTEGER PRIMARY KEY,kept_id INTEGER NOT NULL,iou REAL NOT NULL);
                CREATE INDEX suppression_kept ON suppression(kept_id);
                CREATE VIRTUAL TABLE kept_spatial USING rtree(id,minx,maxx,miny,maxy);
                ''')
                self.db.executemany('INSERT INTO meta VALUES (?,?)',[('schema',str(self.SCHEMA)),('identity',canonical(identity)),('total_tiles',str(total_tiles))]); self.db.commit()
            meta=dict(self.db.execute('SELECT key,value FROM meta'))
            if meta!={'schema':str(self.SCHEMA),'identity':canonical(identity),'total_tiles':str(total_tiles)}: raise ValueError('Run identity or schema mismatch; use a new run directory')
            self.validate()
        except BaseException:
            self.db.close(); raise
    def __enter__(self): return self
    def __exit__(self,*args): self.db.close()
    def count(self,table):
        if table not in ('tiles','candidates','kept','suppression'): raise ValueError(table)
        return self.db.execute('SELECT count(*) FROM '+table).fetchone()[0]
    def completed(self): return {r[0] for r in self.db.execute('SELECT tile FROM tiles')}
    def _digest(self,tile):
        h=hashlib.sha256(); n=0
        for cid,score,geom,owned,props in self.db.execute('SELECT cid,score,geom,owned,props FROM candidates WHERE tile=? ORDER BY cid',(tile,)):
            h.update(canonical([cid,score,owned,props]).encode()); h.update(geom); n+=1
        return n,h.hexdigest()
    def validate(self):
        if self.db.execute('PRAGMA integrity_check').fetchone()[0]!='ok': raise ValueError('Corrupt SQLite state')
        for tile,n,digest in self.db.execute('SELECT tile,n,digest FROM tiles'):
            if not 0<=tile<self.total_tiles or self._digest(tile)!=(n,digest): raise ValueError('Corrupt tile payload or checksum')
        if self.db.execute('SELECT count(*) FROM candidates WHERE tile NOT IN (SELECT tile FROM tiles)').fetchone()[0]: raise ValueError('Orphan candidates')
    def commit_tile(self,tile,rows,seconds):
        if not 0<=tile<self.total_tiles: raise ValueError('Invalid tile')
        with self.db:
            if self.db.execute('SELECT 1 FROM tiles WHERE tile=?',(tile,)).fetchone(): raise ValueError('Tile already committed')
            for r in rows:
                g=r['geometry']; score=float(r['confidence'])
                if r['source_tile']!=tile or g.is_empty or not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon') or not 0<=score<=1: raise ValueError('Invalid candidate')
                props={k:v for k,v in r.items() if k not in ('geometry','confidence','source_tile','candidate_id','owned','source_tiles','suppressed_candidates','rank')}
                self.db.execute('INSERT INTO candidates(cid,tile,score,geom,owned,props) VALUES (?,?,?,?,?,?)',(r['candidate_id'],tile,score,g.wkb,int(r['owned']),canonical(props)))
            n,digest=self._digest(tile)
            self.db.execute('INSERT INTO tiles VALUES (?,?,?,?)',(tile,seconds,n,digest))
    def stitch(self,iou,check=None):
        # Replayable derived state. Raw completed tiles remain immutable.
        with self.db:
            for table in ('kept','suppression','kept_spatial'): self.db.execute('DELETE FROM '+table)
        rank=0
        cursor=self.db.execute('SELECT id,tile,geom FROM candidates WHERE owned=1 ORDER BY score DESC,cid')
        for n,(cid,tile,blob) in enumerate(cursor):
            if check and n%128==0: check()
            g=wkb.loads(blob); x0,y0,x1,y1=g.bounds; match=None
            neighbors=self.db.execute('''SELECT c.id,c.tile,c.geom FROM kept_spatial r JOIN kept k ON k.id=r.id JOIN candidates c ON c.id=k.id
            WHERE r.maxx>=? AND r.minx<=? AND r.maxy>=? AND r.miny<=? ORDER BY k.rank''',(x0,x1,y0,y1))
            for kid,ktile,kblob in neighbors:
                if tile==ktile: continue
                s=wkb.loads(kblob); inter=g.intersection(s).area
                overlap=inter/(g.area+s.area-inter)
                if overlap>=iou: match=(kid,overlap); break
            with self.db:
                if match: self.db.execute('INSERT INTO suppression VALUES (?,?,?)',(cid,*match))
                else:
                    self.db.execute('INSERT INTO kept VALUES (?,?)',(cid,rank)); rank+=1
                    self.db.execute('INSERT INTO kept_spatial VALUES (?,?,?,?,?)',(cid,x0,x1,y0,y1))
    def records(self):
        for cid,name,tile,score,blob,props,rank in self.db.execute('SELECT c.id,c.cid,c.tile,c.score,c.geom,c.props,k.rank FROM kept k JOIN candidates c ON c.id=k.id ORDER BY k.rank'):
            contributors=[tile]; suppressed=[]
            for source,name2 in self.db.execute('SELECT c.tile,c.cid FROM suppression s JOIN candidates c ON c.id=s.id WHERE s.kept_id=? ORDER BY c.cid',(cid,)):
                contributors.append(source); suppressed.append(name2)
            yield dict(candidate_id=name,source_tile=tile,confidence=score,geometry=wkb.loads(blob),rank=rank,
                       source_tiles=sorted(set(contributors)),suppressed_candidates=suppressed,**json.loads(props))
