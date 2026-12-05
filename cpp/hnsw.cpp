// HNSW (Hierarchical Navigable Small World) approximate nearest neighbour index.
// Written from scratch after Malkov & Yashunin, 2018 (arXiv:1603.09320).
// Squared L2 distance. Exposed through a plain C API so Python can call it with ctypes.
//
// Build:  g++ -O3 -march=native -shared -fPIC -std=c++17 -o libhnsw.so hnsw.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <random>
#include <utility>
#include <vector>

namespace {

using Candidate = std::pair<float, int>;  // (distance, internal id)

class HNSW {
public:
    HNSW(int dim, int M, int efConstruction, int maxElements, unsigned seed)
        : dim_(dim),
          M_(M),
          maxM0_(2 * M),
          efConstruction_(std::max(efConstruction, M)),
          levelMult_(1.0 / std::log(static_cast<double>(M))),
          rng_(seed) {
        vectors_.reserve(static_cast<size_t>(maxElements) * dim);
        links_.reserve(maxElements);
        labels_.reserve(maxElements);
    }

    int size() const { return static_cast<int>(labels_.size()); }

    void add(const float* vec, int label) {
        const int id = size();
        vectors_.insert(vectors_.end(), vec, vec + dim_);
        labels_.push_back(label);

        const int level = randomLevel();
        links_.emplace_back(level + 1);

        if (entryPoint_ < 0) {
            entryPoint_ = id;
            maxLevel_ = level;
            return;
        }

        // Phase 1: greedy descent through the layers above the new node's level.
        int current = entryPoint_;
        float currentDist = distance(vec, data(current));
        for (int layer = maxLevel_; layer > level; --layer) {
            greedyStep(vec, layer, current, currentDist);
        }

        // Phase 2: at each layer from min(level, maxLevel) down to 0,
        // find efConstruction candidates, keep the best M by the diversity heuristic,
        // and link both ways.
        std::vector<int> entryPoints{current};
        for (int layer = std::min(level, maxLevel_); layer >= 0; --layer) {
            std::vector<Candidate> found = searchLayer(vec, entryPoints, efConstruction_, layer);
            std::vector<int> neighbours = selectNeighbours(found, M_);
            links_[id][layer] = neighbours;

            const int cap = (layer == 0) ? maxM0_ : M_;
            for (int nb : neighbours) {
                std::vector<int>& back = links_[nb][layer];
                back.push_back(id);
                if (static_cast<int>(back.size()) > cap) {
                    std::vector<Candidate> cands;
                    cands.reserve(back.size());
                    for (int x : back) cands.emplace_back(distance(data(nb), data(x)), x);
                    std::sort(cands.begin(), cands.end());
                    back = selectNeighbours(cands, cap);
                }
            }

            entryPoints.clear();
            for (const Candidate& c : found) entryPoints.push_back(c.second);
        }

        if (level > maxLevel_) {
            maxLevel_ = level;
            entryPoint_ = id;
        }
    }

    // Returns number of results written. Results are sorted by ascending distance.
    int search(const float* query, int k, int ef, int* outLabels, float* outDists) const {
        if (entryPoint_ < 0) return 0;
        int current = entryPoint_;
        float currentDist = distance(query, data(current));
        for (int layer = maxLevel_; layer > 0; --layer) {
            greedyStep(query, layer, current, currentDist);
        }
        std::vector<Candidate> found = searchLayer(query, {current}, std::max(ef, k), 0);
        const int n = std::min<int>(k, static_cast<int>(found.size()));
        for (int i = 0; i < n; ++i) {
            outLabels[i] = labels_[found[i].second];
            outDists[i] = found[i].first;
        }
        return n;
    }

private:
    const float* data(int id) const { return vectors_.data() + static_cast<size_t>(id) * dim_; }

    float distance(const float* a, const float* b) const {
        float sum = 0.0f;
        for (int i = 0; i < dim_; ++i) {
            const float d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }

    int randomLevel() {
        std::uniform_real_distribution<double> uni(std::numeric_limits<double>::min(), 1.0);
        return static_cast<int>(-std::log(uni(rng_)) * levelMult_);
    }

    // Move to the closest neighbour repeatedly until no neighbour is closer (ef = 1 search).
    void greedyStep(const float* query, int layer, int& current, float& currentDist) const {
        bool improved = true;
        while (improved) {
            improved = false;
            for (int nb : links_[current][layer]) {
                const float d = distance(query, data(nb));
                if (d < currentDist) {
                    currentDist = d;
                    current = nb;
                    improved = true;
                }
            }
        }
    }

    // Best-first search on one layer. Returns up to ef closest nodes, ascending by distance.
    std::vector<Candidate> searchLayer(const float* query, const std::vector<int>& entryPoints,
                                       int ef, int layer) const {
        // Per-thread visited marks. An epoch counter avoids clearing the array on every call.
        thread_local std::vector<uint32_t> visited;
        thread_local uint32_t epoch = 0;
        if (visited.size() < labels_.size()) visited.resize(labels_.capacity() + 1, 0);
        if (++epoch == 0) {
            std::fill(visited.begin(), visited.end(), 0);
            epoch = 1;
        }

        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> toVisit;  // min-heap
        std::priority_queue<Candidate> best;                                                       // max-heap

        for (int ep : entryPoints) {
            if (visited[ep] == epoch) continue;
            visited[ep] = epoch;
            const float d = distance(query, data(ep));
            toVisit.emplace(d, ep);
            best.emplace(d, ep);
        }
        while (static_cast<int>(best.size()) > ef) best.pop();

        while (!toVisit.empty()) {
            const Candidate c = toVisit.top();
            if (c.first > best.top().first && static_cast<int>(best.size()) >= ef) break;
            toVisit.pop();
            for (int nb : links_[c.second][layer]) {
                if (visited[nb] == epoch) continue;
                visited[nb] = epoch;
                const float d = distance(query, data(nb));
                if (static_cast<int>(best.size()) < ef || d < best.top().first) {
                    toVisit.emplace(d, nb);
                    best.emplace(d, nb);
                    if (static_cast<int>(best.size()) > ef) best.pop();
                }
            }
        }

        std::vector<Candidate> out(best.size());
        for (int i = static_cast<int>(best.size()) - 1; i >= 0; --i) {
            out[i] = best.top();
            best.pop();
        }
        return out;
    }

    // Algorithm 4 of the paper: keep a candidate only if it is closer to the base point
    // than to every neighbour already kept. This spreads edges in different directions.
    // Input must be sorted ascending by distance to the base point.
    std::vector<int> selectNeighbours(const std::vector<Candidate>& sorted, int m) const {
        std::vector<int> kept;
        std::vector<int> skipped;
        kept.reserve(m);
        for (const Candidate& c : sorted) {
            if (static_cast<int>(kept.size()) >= m) break;
            bool diverse = true;
            for (int k : kept) {
                if (distance(data(c.second), data(k)) < c.first) {
                    diverse = false;
                    break;
                }
            }
            if (diverse) kept.push_back(c.second);
            else skipped.push_back(c.second);
        }
        // Fill remaining slots with the closest skipped candidates to keep the graph connected.
        for (int s : skipped) {
            if (static_cast<int>(kept.size()) >= m) break;
            kept.push_back(s);
        }
        return kept;
    }

    int dim_;
    int M_;
    int maxM0_;
    int efConstruction_;
    double levelMult_;
    std::mt19937 rng_;

    int entryPoint_ = -1;
    int maxLevel_ = -1;
    std::vector<float> vectors_;                       // flat, size * dim
    std::vector<int> labels_;                          // internal id -> caller label
    std::vector<std::vector<std::vector<int>>> links_; // node -> layer -> neighbours
};

}  // namespace

extern "C" {

void* hnsw_create(int dim, int M, int efConstruction, int maxElements, unsigned seed) {
    return new HNSW(dim, M, efConstruction, maxElements, seed);
}

void hnsw_free(void* index) { delete static_cast<HNSW*>(index); }

int hnsw_size(void* index) { return static_cast<HNSW*>(index)->size(); }

void hnsw_add_batch(void* index, const float* vectors, const int* labels, int n, int dim) {
    HNSW* h = static_cast<HNSW*>(index);
    for (int i = 0; i < n; ++i) h->add(vectors + static_cast<size_t>(i) * dim, labels[i]);
}

int hnsw_search(void* index, const float* query, int k, int ef, int* outLabels, float* outDists) {
    return static_cast<HNSW*>(index)->search(query, k, ef, outLabels, outDists);
}

// Runs n queries. Unfilled slots get label -1.
void hnsw_search_batch(void* index, const float* queries, int n, int dim, int k, int ef,
                       int* outLabels, float* outDists) {
    HNSW* h = static_cast<HNSW*>(index);
    for (int i = 0; i < n; ++i) {
        int* labels = outLabels + static_cast<size_t>(i) * k;
        float* dists = outDists + static_cast<size_t>(i) * k;
        const int got = h->search(queries + static_cast<size_t>(i) * dim, k, ef, labels, dists);
        for (int j = got; j < k; ++j) {
            labels[j] = -1;
            dists[j] = std::numeric_limits<float>::infinity();
        }
    }
}

}  // extern "C"
