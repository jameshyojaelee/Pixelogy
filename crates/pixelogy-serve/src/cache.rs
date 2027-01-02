use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};

/// Lookup key for a cached binary pyramid tile.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TileCacheKey {
    pub asset_id: String,
    pub level: usize,
    pub tx: u32,
    pub ty: u32,
    pub tile_size: u32,
}

/// Wire-ready binary pyramid tile payload (100% compatible with `bioimg://localhost/pyramid/...`).
#[derive(Debug, Clone)]
pub struct CachedTile {
    pub asset_id: String,
    pub width: u32,
    pub height: u32,
    pub dtype: String,
    pub effective_bit_depth: u8,
    pub samples_per_pixel: u16,
    pub sha256: String,
    pub level: usize,
    pub downsample: f64,
    pub bytes: Vec<u8>,
}

/// Runtime telemetry snapshot for the bounded LRU tile cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileCacheStats {
    pub cached_tiles: usize,
    pub cached_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[derive(Debug)]
struct InnerCache {
    entries: HashMap<TileCacheKey, (Arc<CachedTile>, u64)>,
    lru_queue: VecDeque<(TileCacheKey, u64)>,
    next_seq: u64,
    total_bytes: usize,
    max_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl InnerCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru_queue: VecDeque::new(),
            next_seq: 1,
            total_bytes: 0,
            max_bytes: max_bytes.max(1),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }

    fn get(&mut self, key: &TileCacheKey) -> Option<Arc<CachedTile>> {
        if let Some((tile, seq)) = self.entries.get_mut(key) {
            let new_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1).max(1);
            *seq = new_seq;
            let cloned = Arc::clone(tile);
            self.lru_queue.push_back((key.clone(), new_seq));
            self.hits = self.hits.saturating_add(1);
            self.compact_queue_if_needed();
            Some(cloned)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    fn insert(&mut self, key: TileCacheKey, tile: Arc<CachedTile>) {
        let tile_bytes = tile.bytes.len();
        if tile_bytes > self.max_bytes {
            return;
        }
        if let Some((old, _)) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes.len());
        }
        while !self.entries.is_empty()
            && self.total_bytes.saturating_add(tile_bytes) > self.max_bytes
        {
            let Some((candidate_key, candidate_seq)) = self.lru_queue.pop_front() else {
                break;
            };
            let is_live = self
                .entries
                .get(&candidate_key)
                .is_some_and(|(_, live_seq)| *live_seq == candidate_seq);
            if is_live {
                if let Some((evicted, _)) = self.entries.remove(&candidate_key) {
                    self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes.len());
                    self.evictions = self.evictions.saturating_add(1);
                }
            }
        }
        let seq = self.alloc_seq();
        self.total_bytes = self.total_bytes.saturating_add(tile_bytes);
        self.entries.insert(key.clone(), (tile, seq));
        self.lru_queue.push_back((key, seq));
        self.compact_queue_if_needed();
    }

    fn compact_queue_if_needed(&mut self) {
        let limit = self.entries.len().saturating_mul(4).max(256);
        if self.lru_queue.len() <= limit {
            return;
        }
        let entries = &self.entries;
        self.lru_queue.retain(|(k, seq)| {
            entries
                .get(k)
                .is_some_and(|(_, live_seq)| *live_seq == *seq)
        });
    }

    fn stats(&self) -> TileCacheStats {
        TileCacheStats {
            cached_tiles: self.entries.len(),
            cached_bytes: self.total_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

/// Thread-safe byte-bounded LRU pyramid tile cache.
#[derive(Debug, Clone)]
pub struct TileLruCache {
    inner: Arc<RwLock<InnerCache>>,
}

impl TileLruCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(InnerCache::new(max_bytes))),
        }
    }

    pub fn get(&self, key: &TileCacheKey) -> Option<Arc<CachedTile>> {
        self.inner.write().ok()?.get(key)
    }

    pub fn insert(&self, key: TileCacheKey, tile: Arc<CachedTile>) {
        if let Ok(mut guard) = self.inner.write() {
            guard.insert(key, tile);
        }
    }

    pub fn stats(&self) -> TileCacheStats {
        self.inner
            .read()
            .map(|g| g.stats())
            .unwrap_or(TileCacheStats {
                cached_tiles: 0,
                cached_bytes: 0,
                max_bytes: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_tile(id: &str, bytes_len: usize) -> Arc<CachedTile> {
        Arc::new(CachedTile {
            asset_id: id.to_string(),
            width: 8,
            height: 8,
            dtype: "uint8".to_string(),
            effective_bit_depth: 8,
            samples_per_pixel: 1,
            sha256: "00".repeat(32),
            level: 0,
            downsample: 1.0,
            bytes: vec![42u8; bytes_len],
        })
    }

    #[test]
    fn lru_evicts_least_recently_used_under_byte_budget() {
        let cache = TileLruCache::new(200);
        let k1 = TileCacheKey {
            asset_id: "a".into(),
            level: 0,
            tx: 0,
            ty: 0,
            tile_size: 64,
        };
        let k2 = TileCacheKey {
            asset_id: "a".into(),
            level: 0,
            tx: 1,
            ty: 0,
            tile_size: 64,
        };
        let k3 = TileCacheKey {
            asset_id: "a".into(),
            level: 0,
            tx: 2,
            ty: 0,
            tile_size: 64,
        };

        cache.insert(k1.clone(), dummy_tile("a", 100));
        cache.insert(k2.clone(), dummy_tile("a", 100));
        // Touch k1 so k2 becomes LRU
        assert!(cache.get(&k1).is_some());
        cache.insert(k3.clone(), dummy_tile("a", 100));

        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k3).is_some());
        let st = cache.stats();
        assert_eq!(st.cached_tiles, 2);
        assert_eq!(st.cached_bytes, 200);
        assert_eq!(st.evictions, 1);
    }
}
