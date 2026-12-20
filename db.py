import sqlite3
import time
import numpy as np
from reid import signature, similarity

SAMPLES_TO_DECIDE = 5      
MATCH_THRESHOLD = 0.85    
BLEND = 0.2               
DEBUG = True               

class IdentityDB:
    def __init__(self, path="identities.db", timeout=2.0):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.timeout = timeout   
        self.active = {}         
        self.pending = {}       
        self._create_tables()
        cur = self.conn.execute(
            "INSERT INTO sessions (started) VALUES (?)", (time.time(),))
        self.session_id = cur.lastrowid
        self.conn.commit()
    def _create_tables(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS identities (
            uid INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT,
            name TEXT,
            first_seen REAL,
            last_seen REAL,
            total_seconds REAL DEFAULT 0,
            sighting_count INTEGER DEFAULT 0,
            signature BLOB
        );
        CREATE TABLE IF NOT EXISTS sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            started REAL,
            ended REAL
        );
        CREATE TABLE IF NOT EXISTS sightings (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid INTEGER,
            session_id INTEGER,
            start REAL,
            end REAL
        );
        """)
        self.conn.commit()

    def update(self, objects, frame):
        """Call once per frame. Adds 'uid' and 'returning' keys to each object."""
        now = time.time()
        seen = set()
        for o in objects:
            tid = o["id"]
            seen.add(tid)
            sig = signature(frame, o["box"])
            if tid not in self.active:
                p = self.pending.setdefault(tid, {"sigs": []})
                if sig is not None:
                    p["sigs"].append(sig)
                if len(p["sigs"]) < SAMPLES_TO_DECIDE:
                    o["uid"] = None          # still deciding
                    o["returning"] = False
                    o["name"] = None
                    continue
                self._resolve(tid, o["label"], p["sigs"], now)
                del self.pending[tid]
            a = self.active[tid]
            a["last_seen"] = now
            if sig is not None:
                a["sig_sum"] += sig
                a["sig_n"] += 1
            o["uid"] = a["uid"]
            o["returning"] = a["returning"]
            o["name"] = a["name"]
        for tid in list(self.pending):
            if tid not in seen:
                del self.pending[tid]
        for tid in list(self.active):
            if tid not in seen and now - self.active[tid]["last_seen"] > self.timeout:
                self._close(tid)
        return objects

    def _resolve(self, tid, label, sigs, now):
        mean_sig = np.mean(sigs, axis=0).astype(np.float32)
        busy = {a["uid"] for a in self.active.values()}  # already on screen
        uid = self._find_match(label, mean_sig, busy)
        returning = uid is not None
        if uid is None:
            uid = self._new_identity(label, mean_sig, now)
        cur = self.conn.execute(
            "INSERT INTO sightings (uid, session_id, start, end) VALUES (?, ?, ?, ?)",
            (uid, self.session_id, now, now))
        self.conn.execute(
            "UPDATE identities SET sighting_count = sighting_count + 1 WHERE uid = ?",
            (uid,))
        self.conn.commit()
        self.active[tid] = {
            "uid": uid, "sighting_id": cur.lastrowid,
            "start": now, "last_seen": now, "returning": returning,
            "sig_sum": mean_sig.copy(), "sig_n": 1,
            "name": self.get_name(uid),
        }
    def _find_match(self, label, sig, busy):
        rows = self.conn.execute(
            "SELECT uid, signature FROM identities "
            "WHERE label = ? AND signature IS NOT NULL", (label,)).fetchall()
        best_uid, best = None, 0.0
        for r in rows:
            if r["uid"] in busy:
                continue
            s = similarity(sig, np.frombuffer(r["signature"], dtype=np.float32))
            if DEBUG:
                print(f"  compare with uid {r['uid']}: {s:.2f}")
            if s > best:
                best_uid, best = r["uid"], s
        return best_uid if best >= MATCH_THRESHOLD else None

    def _new_identity(self, label, sig, now):
        cur = self.conn.execute(
            "INSERT INTO identities (label, first_seen, last_seen, signature) "
            "VALUES (?, ?, ?, ?)", (label, now, now, sig.tobytes()))
        return cur.lastrowid

    def _close(self, tid):
        a = self.active.pop(tid)
        duration = a["last_seen"] - a["start"]
        mean = a["sig_sum"] / a["sig_n"]
        row = self.conn.execute(
            "SELECT signature FROM identities WHERE uid = ?", (a["uid"],)).fetchone()
        old = np.frombuffer(row["signature"], dtype=np.float32)
        new = (1 - BLEND) * old + BLEND * mean
        new = (new / new.sum()).astype(np.float32)
        self.conn.execute(
            "UPDATE sightings SET end = ? WHERE sighting_id = ?",
            (a["last_seen"], a["sighting_id"]))
        self.conn.execute(
            "UPDATE identities SET last_seen = ?, total_seconds = total_seconds + ?, "
            "signature = ? WHERE uid = ?",
            (a["last_seen"], duration, new.tobytes(), a["uid"]))
        self.conn.commit()

    def rename(self, uid, name):
        name = name.strip() or None
        self.conn.execute("UPDATE identities SET name = ? WHERE uid = ?", (name, uid))
        self.conn.commit()
        for a in self.active.values():
            if a["uid"] == uid:
                a["name"] = name
    def get_name(self, uid):
        row = self.conn.execute(
            "SELECT name FROM identities WHERE uid = ?", (uid,)).fetchone()
        return row["name"] if row else None
    def close(self):
        for tid in list(self.active):
            self._close(tid)
        self.conn.execute(
            "UPDATE sessions SET ended = ? WHERE session_id = ?",
            (time.time(), self.session_id))
        self.conn.commit()
        self.conn.close()