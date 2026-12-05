"""Parameterized SQLite metadata lookups, independent of retrieval scores."""
import sqlite3

class MetadataIndex:
    def __init__(self, docs):
        self.db=sqlite3.connect(":memory:",check_same_thread=False)
        self.db.execute("CREATE TABLE documents (ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE, category TEXT NOT NULL)")
        self.db.executemany("INSERT INTO documents VALUES (?,?,?)",[(i,d.id,d.category) for i,d in enumerate(docs)])
        self.db.execute("CREATE INDEX category_idx ON documents(category)")
        self.db.commit()
    def allowed(self,category):
        if category is None:
            return [r[0] for r in self.db.execute("SELECT ordinal FROM documents ORDER BY ordinal")]
        return [r[0] for r in self.db.execute("SELECT ordinal FROM documents WHERE category=? ORDER BY ordinal",(category,))]
