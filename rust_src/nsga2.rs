// =============================================================================
// nsga2.rs — NSGA-II loop: non-dominated sort, crowding distance, main loop.
//
// Implements the fast non-dominated sort (Deb 2002) and crowding-distance
// selection as the Python sorting.py + network.py optimize() do, then wraps
// the full generation loop for exposure via RustNetwork.optimize().
// Initialization (cold_start here; hot starts are built in network.rs) is
// separate from optimization: optimize() takes the initial population.
//
// Mirrors dbnsga/optimization/network.py: cold_start / optimize /
// cull_identical / evaluate_population / rank_population / cull_population /
// cross_population / mutate_population / compute_hypervolume.
// =============================================================================

use rand::Rng;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::collections::HashMap;

use crate::types::*;
use crate::ga;
use crate::solve;
use crate::evaluate;
use crate::progress::{tqdm_bar, ProgressWriter};

// ---------------------------------------------------------------------------
// fast_non_dominated_sort
//
// Returns rank[i] for each solution index, where rank 0 = Pareto front.
// Minimisation assumed for all objectives.
// ---------------------------------------------------------------------------

pub fn fast_non_dominated_sort(fitness: &[Vec<f64>]) -> Vec<usize> {
    let n = fitness.len();
    if n == 0 {
        return Vec::new();
    }

    let mut dominated:         Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut domination_count:  Vec<usize>      = vec![0; n];

    for i in 0..n {
        for j in 0..n {
            if i == j { continue; }
            // Does i dominate j?  all i[k] ≤ j[k]  AND  some i[k] < j[k]
            let all_le = fitness[i].iter().zip(&fitness[j]).all(|(a, b)| a <= b);
            let any_lt = fitness[i].iter().zip(&fitness[j]).any(|(a, b)| a < b);
            if all_le && any_lt {
                dominated[i].push(j);
                domination_count[j] += 1;
            }
        }
    }

    let mut ranks = vec![0usize; n];
    let mut front: Vec<usize> = (0..n).filter(|&i| domination_count[i] == 0).collect();
    let mut rank_idx = 0usize;

    while !front.is_empty() {
        let mut next_front = Vec::new();
        for &i in &front {
            ranks[i] = rank_idx;
            for &j in &dominated[i] {
                domination_count[j] -= 1;
                if domination_count[j] == 0 {
                    next_front.push(j);
                }
            }
        }
        rank_idx += 1;
        front = next_front;
    }

    ranks
}

// ---------------------------------------------------------------------------
// dense_rank_single_objective
//
// Single-objective drop-in for fast_non_dominated_sort. At m = 1, Pareto
// dominance (all_le && any_lt) collapses to a plain '<' comparison, so
// ranking is just the dense rank of each value in sorted order (ties share
// a rank). Produces identical rank values to fast_non_dominated_sort at
// m = 1, in O(n log n) instead of O(n^2). Mirrors Python's
// dense_rank_single_objective() in sorting.py.
// ---------------------------------------------------------------------------

pub fn dense_rank_single_objective(fitness: &[Vec<f64>]) -> Vec<usize> {
    let n = fitness.len();
    if n == 0 {
        return Vec::new();
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| fitness[a][0].total_cmp(&fitness[b][0]));

    let mut ranks = vec![0usize; n];
    let mut rank = 0usize;
    for w in 1..n {
        if fitness[order[w]][0] != fitness[order[w - 1]][0] {
            rank += 1;
        }
        ranks[order[w]] = rank;
    }

    ranks
}

// ---------------------------------------------------------------------------
// crowding_distance_order
//
// Returns indices sorted by crowding distance descending (most diverse first).
// Mirrors Python's crowding_distance_assignment() from sorting.py.
// ---------------------------------------------------------------------------

pub fn crowding_distance_order(fitness: &[Vec<f64>]) -> Vec<usize> {
    let n = fitness.len();
    if n == 0 {
        return Vec::new();
    }
    let m = fitness[0].len();

    let mut distances = vec![0.0f64; n];

    for obj in 0..m {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| fitness[a][obj].total_cmp(&fitness[b][obj]));

        let min_val = fitness[order[0]][obj];
        let max_val = fitness[order[n - 1]][obj];
        let range   = max_val - min_val;

        if range == 0.0 { continue; }

        distances[order[0]]     = f64::INFINITY;
        distances[order[n - 1]] = f64::INFINITY;

        for j in 1..n - 1 {
            let prev = fitness[order[j - 1]][obj];
            let next = fitness[order[j + 1]][obj];
            distances[order[j]] += ((next - prev) / range).powi(2);
        }
    }

    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&a, &b| distances[b].total_cmp(&distances[a]));
    sorted
}

// ---------------------------------------------------------------------------
// rank_population
//
// Assigns a rank to every solution. Mirrors Python's Network.rank_population():
//   - Solutions are grouped by penalty, lowest penalty first (infinite last).
//   - Each group is ranked with NSGA-II dominance (or the dense single-
//     objective rank), offset so that every rank in a group is strictly
//     higher than every rank in the groups before it.
// Infeasible solutions never get here (see solve_and_evaluate_population).
// ---------------------------------------------------------------------------

pub fn rank_population(population: &mut [Solution], single_objective: bool) {
    let rank_fn: fn(&[Vec<f64>]) -> Vec<usize> = if single_objective {
        dense_rank_single_objective
    } else {
        fast_non_dominated_sort
    };

    // Unique penalties in ascending order (np.unique)
    let mut penalties: Vec<f64> = population.iter()
        .map(|s| s.penalty)
        .collect();
    penalties.sort_by(|a, b| a.total_cmp(b));
    penalties.dedup();

    let mut min_rank = 0usize;

    for penalty in penalties {
        let members: Vec<usize> = (0..population.len())
            .filter(|&i| population[i].penalty == penalty)
            .collect();

        let fit: Vec<Vec<f64>> = members.iter().map(|&i| population[i].fitness.clone()).collect();
        let ranks = rank_fn(&fit);

        for (pos, &idx) in members.iter().enumerate() {
            population[idx].update_rank(ranks[pos] + min_rank);
        }

        min_rank += ranks.iter().copied().max().unwrap_or(0) + 1;
    }
}

// ---------------------------------------------------------------------------
// truncate_by_rank
//
// Single-objective drop-in for the rank/crowding-distance front-filling
// loop in cull_population. Since ties in single-objective rank correspond
// to identical fitness values, any tie-break among them yields the same
// fitness distribution, so a stable sort on rank followed by truncation is
// sufficient - no crowding distance or front-by-front bookkeeping needed.
// Mirrors Python's truncate_by_rank() in sorting.py.
// ---------------------------------------------------------------------------

pub fn truncate_by_rank<R: Rng>(
    pool: Vec<Solution>,
    size: usize,
    rng:  &mut R,
) -> Vec<Solution> {
    let mut ranked: Vec<usize> = (0..pool.len()).collect();
    ranked.sort_by_key(|&i| pool[i].rank);

    let mut next_gen: Vec<usize> = ranked.into_iter().take(size).collect();

    if next_gen.is_empty() {
        return Vec::new();
    }

    let current = next_gen.len();
    if current < size {
        let extras: Vec<usize> = (0..size - current)
            .map(|_| next_gen[rng.gen_range(0..current)])
            .collect();
        next_gen.extend(extras);
    }

    next_gen.into_iter().map(|i| pool[i].clone()).collect()
}

// ---------------------------------------------------------------------------
// cull_identical
//
// Where solutions are identical in fitness and penalty, keeps only
// the oldest (the last of them if several share the greatest age); the
// remaining order is unchanged. Mirrors Python's Network.cull_identical().
// ---------------------------------------------------------------------------

pub fn cull_identical(population: Vec<Solution>) -> Vec<Solution> {
    // Adding 0.0 turns -0.0 into 0.0, which compare equal in Python
    let key = |sol: &Solution| -> Vec<u64> {
        sol.fitness.iter()
            .chain(std::iter::once(&sol.penalty))
            .map(|&v| (v + 0.0).to_bits())
            .collect()
    };

    let mut oldest: HashMap<Vec<u64>, usize> = HashMap::new();
    for (i, sol) in population.iter().enumerate() {
        let kept = oldest.entry(key(sol)).or_insert(i);
        if sol.age >= population[*kept].age {
            *kept = i;
        }
    }

    let mut keep: Vec<bool> = vec![false; population.len()];
    for &i in oldest.values() {
        keep[i] = true;
    }

    population.into_iter()
        .zip(keep)
        .filter_map(|(sol, kept)| if kept { Some(sol) } else { None })
        .collect()
}

// ---------------------------------------------------------------------------
// cull_population
//
// Selects `size` solutions from `pool` using front rank then crowding
// distance, as Python's Network.cull_population(). A pool smaller than
// `size` is filled up with random copies of the selected solutions.
// ---------------------------------------------------------------------------

pub fn cull_population<R: Rng>(
    pool:             Vec<Solution>,
    size:             usize,
    single_objective: bool,
    rng:              &mut R,
) -> Vec<Solution> {
    let n = pool.len();
    if n == size {
        return pool;
    }

    if single_objective {
        // No trade-off fronts to preserve diversity across, and ranks are
        // typically near-unique for a continuous objective - the front-by-
        // front loop below degrades toward O(n^2) in that case. A stable
        // sort on rank is equivalent (same fitness distribution kept) and
        // is O(n log n). Mirrors Python's truncate_by_rank() in sorting.py.
        return truncate_by_rank(pool, size, rng);
    }

    let max_rank = pool.iter().map(|s| s.rank).max().unwrap_or(0);

    // Crowding-distance order over all candidates (global, like Python)
    let fitness: Vec<Vec<f64>> = pool.iter().map(|s| s.fitness.clone()).collect();
    let cd_order = crowding_distance_order(&fitness);

    let mut next_gen: Vec<usize> = Vec::with_capacity(size);

    'outer: for front_rank in 0..=max_rank {
        let in_front: Vec<usize> = (0..n)
            .filter(|&i| pool[i].rank == front_rank)
            .collect();

        let remaining = size.saturating_sub(next_gen.len());
        if remaining == 0 { break; }

        if in_front.len() <= remaining {
            next_gen.extend_from_slice(&in_front);
        } else {
            // Take the `remaining` most diverse from this front
            let mut added = 0;
            for &global_idx in &cd_order {
                if in_front.contains(&global_idx) {
                    next_gen.push(global_idx);
                    added += 1;
                    if added >= remaining {
                        break 'outer;
                    }
                }
            }
        }
    }

    if next_gen.is_empty() {
        return Vec::new();
    }

    // If still short (small pool), fill by random duplication
    let current = next_gen.len();
    if current < size {
        let extras: Vec<usize> = (0..size - current)
            .map(|_| next_gen[rng.gen_range(0..current)])
            .collect();
        next_gen.extend(extras);
    }

    next_gen.into_iter().map(|i| pool[i].clone()).collect()
}

// ---------------------------------------------------------------------------
// solve_and_evaluate_population (parallel)
//
// Mirrors Python's Network.evaluate_population(): solve, then evaluate.
// Infeasible solutions (no feasible tour at all) are removed.
// ---------------------------------------------------------------------------

fn solve_and_evaluate_population(data: &NetworkData, population: &mut Vec<Solution>) {
    population.par_iter_mut().for_each(|sol| {
        solve::solve(data, sol);
        if sol.feasible {
            evaluate::evaluate(data, sol);
        }
    });

    population.retain(|sol| sol.feasible);
}

// ---------------------------------------------------------------------------
// hypervolume
//
// Exact hypervolume (minimisation) dominated by `points` and bounded by
// `reference`, for any number of objectives. Stands in for pygmo's
// hypervolume(points).compute(reference), which picks between 2D, 3D and
// N-dimensional algorithms:
//   - 2 objectives: sweep, O(n log n).
//   - 3 or more: points are taken worst-first in the last objective, so the
//     volume each adds to the points after it is a slab whose cross-section
//     has one objective fewer (the recursion of the WFG algorithm). Three
//     objectives cost O(n^2 log n); the cost grows quickly from there.
// No point may exceed `reference`. Points are sorted on all objectives first,
// so rounding, and hence the result, does not depend on their order.
// ---------------------------------------------------------------------------

pub fn hypervolume(mut points: Vec<Vec<f64>>, reference: &[f64]) -> f64 {
    let m = reference.len();
    if points.is_empty() || m == 0 {
        return 0.0;
    }

    // Ascending on the last objective, ties broken by the ones before it
    points.sort_by(|a, b| {
        a.iter().rev()
            .zip(b.iter().rev())
            .map(|(x, y)| x.total_cmp(y))
            .find(|order| order.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if m == 1 {
        return reference[0] - points[0][0];
    }

    if m == 2 {
        let mut area  = 0.0;
        let mut bound = reference[0];
        for p in &points {
            if p[0] < bound {
                area += (bound - p[0]) * (reference[1] - p[1]);
                bound = p[0];
            }
        }
        return area;
    }

    let last = m - 1;
    let sub_reference = &reference[..last];
    let mut volume = 0.0;

    // Worst last objective first: every point in points[..i] is at least as
    // good as points[i] in it
    for i in (0..points.len()).rev() {
        let p = &points[i];
        let height = reference[last] - p[last];
        if height <= 0.0 {
            continue;
        }

        // The remaining points, limited to the region dominated by p
        let mut limited: Vec<Vec<f64>> = points[..i].iter()
            .map(|q| p[..last].iter().zip(q).map(|(a, b)| a.max(*b)).collect())
            .collect();

        // The 2D sweep skips dominated points itself
        if last > 2 {
            limited = non_dominated_points(limited);
        }

        let section: f64 = p[..last].iter()
            .zip(sub_reference)
            .map(|(x, r)| r - x)
            .product();

        volume += height * (section - hypervolume(limited, sub_reference));
    }

    volume
}

/// Drop points that another point dominates or equals (one of each set of
/// equal points is kept).
fn non_dominated_points(points: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let covers = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x <= y);

    let mut kept: Vec<Vec<f64>> = Vec::new();
    for point in points {
        if kept.iter().any(|k| covers(k, &point)) {
            continue;
        }
        kept.retain(|k| !covers(&point, k));
        kept.push(point);
    }
    kept
}

// ---------------------------------------------------------------------------
// population_reference_point
//
// Worst value of each objective over the whole population. Mirrors the
// reference_point set once, from the initial population, in Python's
// Network.optimize(). Empty if the population is.
// ---------------------------------------------------------------------------

fn population_reference_point(population: &[Solution]) -> Vec<f64> {
    let mut reference: Vec<f64> = Vec::new();
    for sol in population {
        if reference.is_empty() {
            reference.clone_from(&sol.fitness);
        } else {
            for (r, &value) in reference.iter_mut().zip(&sol.fitness) {
                *r = r.max(value);
            }
        }
    }
    reference
}

// ---------------------------------------------------------------------------
// compute_hypervolume
//
// Progress measure for early termination, higher is better. Mirrors Python's
// Network.compute_hypervolume():
//   - Population of 0 or 1: -(i64::MAX), as Python's -sys.maxsize (finite, so valid JSON).
//   - Single objective: negated mean fitness of the population.
//   - Otherwise: hypervolume of the first front (rank 0) relative to
//     `reference`. Points that are not strictly better than it in every
//     objective add no volume and are ignored; 0 if none are left.
// ---------------------------------------------------------------------------

pub fn compute_hypervolume(
    population:       &[Solution],
    reference:        &[f64],
    single_objective: bool,
) -> f64 {
    if population.len() <= 1 {
        return -(i64::MAX as f64);
    }

    if single_objective {
        let total: f64 = population.iter().map(|s| s.fitness[0]).sum();
        return -total / population.len() as f64;
    }

    let points: Vec<Vec<f64>> = population.iter()
        .filter(|s| s.rank == 0)
        .filter(|s| s.fitness.iter().zip(reference).all(|(x, r)| x < r))
        .map(|s| s.fitness.clone())
        .collect();

    hypervolume(points, reference)
}

// ---------------------------------------------------------------------------
// cold_start
//
// Randomly generate an initial population. Mirrors Python's
// Network.cold_start(). `greedy` selects greedy successor generation
// (ga::generate_successors_greedy); dirichlet_alpha_min / dirichlet_alpha_max
// bound the Dirichlet concentration used by ga::generate_solution();
// same_depot sets each solution's same_depot and its finish depot genes.
// Solutions are generated sequentially on the seeded RNG, so a given seed
// always gives the same population. They are not solved or evaluated here;
// optimize() does that.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cold_start<R: Rng>(
    data:                &NetworkData,
    population_size:     usize,
    greedy:              bool,
    dirichlet_alpha_min: f64,
    dirichlet_alpha_max: f64,
    same_depot:          bool,
    disable_pb:          bool,
    rng:                 &mut R,
) -> Vec<Solution> {
    let bar = tqdm_bar(population_size, disable_pb);

    let population = (0..population_size)
        .map(|_| {
            bar.inc(1);
            ga::generate_solution(data, greedy, dirichlet_alpha_min, dirichlet_alpha_max, same_depot, rng)
        })
        .collect();

    bar.finish();
    population
}

// ---------------------------------------------------------------------------
// optimize — main NSGA-II loop
//
// Exposed via RustNetwork.optimize(). Solving and evaluation run in parallel
// with Rayon; the GA operators run sequentially on the seeded RNG.
// ---------------------------------------------------------------------------

/// Per-solution statistics snapshot (mirrors Python's Solution.statistics()).
#[derive(Clone, Debug)]
pub struct SolutionStats {
    pub rank: usize,
    pub age: usize,
    pub fitness: Vec<f64>,
    pub penalty: f64,
    pub feasible: bool,
    /// Whole-fleet count of each vehicle type, reserves included, indexed by
    /// vehicle type (Python: Solution.statistics()['vehicle_counts']).
    pub vehicle_counts: Vec<usize>,
    /// Whole-fleet count of each supply type, reserves included, indexed by
    /// supply type (Python: Solution.statistics()['port_counts']).
    pub port_counts: Vec<usize>,
    /// Count of each driver type, indexed by driver type (Python:
    /// Solution.statistics()['driver_counts']).
    pub driver_counts: Vec<usize>,
}

/// Per-generation snapshot: one SolutionStats per individual in the population.
#[derive(Clone, Debug)]
pub struct GenerationStats {
    /// Generation number (0 = initial population), as in Python's
    /// generations dict keys.
    pub generation: usize,
    pub stats: Vec<SolutionStats>,
}

impl GenerationStats {
    /// Capture a snapshot of the current population.
    fn capture(data: &NetworkData, generation: usize, population: &[Solution]) -> Self {
        GenerationStats {
            generation,
            stats: population.iter().map(|sol| SolutionStats {
                rank: sol.rank,
                age: sol.age,
                fitness: sol.fitness.clone(),
                penalty: sol.penalty,
                feasible: sol.feasible,
                vehicle_counts: type_counts(&sol.fleet_vehicles, data.n_vehicle_types),
                port_counts: type_counts(&sol.fleet_ports, data.n_supply_types),
                driver_counts: type_counts(&sol.drivers, data.n_driver_types),
            }).collect(),
        }
    }
}

pub struct OptimizeResult {
    pub population: Vec<Solution>,
    /// Stored per-generation statistics, in generation order.
    pub generation_stats: Vec<GenerationStats>,
}

/// Run NSGA-II from `population`, which comes from cold_start() or a hot
/// start (Python's Network.optimize(population=...)). It is solved,
/// evaluated, ranked and culled (or filled up) to `population_size` before the generation loop.
///
/// When `mutation_probability` > 0, each generation mutates the offspring and
/// the existing solutions. With `preserve_pareto`, existing rank-0 solutions
/// are also carried over unmutated, and the mutated ones are empty copies.
/// Without it, existing solutions are mutated in place, so nothing is carried
/// over unmutated. When `mutation_probability` is 0,
/// the whole population is carried over.
///
/// The run stops early when the hypervolume of the first front has not risen
/// by a fraction `improvement_threshold` for more than `retries` generations
/// (counted from the start, checked from `min_iter`; see the loop).
///
/// `progress` optionally records each generation for the progress tracker.
#[allow(clippy::too_many_arguments)]
pub fn optimize<R: Rng>(
    data:                    &NetworkData,
    population:              Vec<Solution>,
    max_iter:                usize,
    min_iter:                usize,
    population_size:         usize,
    mutation_probability:    f64,
    crossover_probability:   f64,
    preserve_pareto:         bool,
    improvement_threshold:   f64,
    retries:                 usize,
    store:                   bool,
    store_interval:          usize,
    disable_pb:              bool,
    mut progress:            Option<ProgressWriter>,
    rng:                     &mut R,
) -> OptimizeResult {

    let single_objective = data.objectives.len() == 1;
    let store_interval   = store_interval.max(1);

    if let Some(writer) = progress.as_mut() {
        writer.start(max_iter, min_iter, retries, single_objective);
    }

    // ---- initial population ------------------------------------------------
    let mut population = population;

    solve_and_evaluate_population(data, &mut population);

    rank_population(&mut population, single_objective);
    population = cull_population(population, population_size, single_objective, rng);

    // ---- generation history ------------------------------------------------
    let mut generation_stats: Vec<GenerationStats> = Vec::new();
    if store {
        generation_stats.push(GenerationStats::capture(data, 0, &population));
    }

    // ---- generation loop ---------------------------------------------------
    let mut retries_used      = 0usize;
    // Hypervolume a generation must exceed to count as an improvement
    let mut target_hypervolume = f64::NEG_INFINITY;
    // Fixed for the whole run, so hypervolumes of different generations compare
    let reference_point      = population_reference_point(&population);
    let mut best_hypervolume =
        compute_hypervolume(&population, &reference_point, single_objective);

    if let Some(writer) = progress.as_mut() {
        writer.iteration(0, best_hypervolume, best_hypervolume, 0);
    }
    let mut converged = false;

    let bar = tqdm_bar(max_iter, disable_pb);

    for idx in 0..max_iter {

        bar.inc(1);

        for sol in &mut population {
            sol.age += 1;
        }

        // Crossover: shuffle the pool, pair consecutive parents; each pair
        // produces two children (Python's cross_population).
        // population_size is made even in RustNetwork.optimize(), so every
        // parent has a partner once the population has been culled.
        population.shuffle(rng);

        let mut offspring: Vec<Solution> = Vec::with_capacity(population.len());
        for pair in population.chunks_exact(2) {
            let (pa, pb) = (&pair[0], &pair[1]);
            offspring.push(ga::cross(data, pa, pb, crossover_probability, rng));
            offspring.push(ga::cross(data, pb, pa, crossover_probability, rng));
        }

        // Mutation (only when probability > 0): the offspring and the existing
        // solutions are all mutated. With preserve_pareto the current first
        // front (rank 0) is kept as is, and it is empty copies of the existing
        // solutions (no rank or age) that are mutated; otherwise the existing
        // solutions themselves are mutated. Without mutation the whole
        // population is preserved and only the offspring are evaluated.
        let preserved: Vec<Solution>;
        let mut altered: Vec<Solution> = offspring;

        if mutation_probability > 0.0 {
            if preserve_pareto {
                altered.extend(population.iter().map(|s| s.empty_copy()));
                preserved = population.into_iter().filter(|s| s.rank == 0).collect();
            } else {
                altered.extend(population);
                preserved = Vec::new();
            }

            for sol in altered.iter_mut() {
                ga::mutate(data, sol, mutation_probability, rng);
                // Mutated solutions lose their rank until ranked again below.
                sol.update_rank(usize::MAX);
            }
        } else {
            preserved = population;
        }

        // Solve + evaluate (parallel). Preserved solutions keep their existing
        // solved state and fitness.
        solve_and_evaluate_population(data, &mut altered);

        // Combine (preserved first, as in Python), rank, cull
        let mut pool = preserved;
        pool.extend(altered);

        if mutation_probability > 0.0 {
            pool = cull_identical(pool);
        }

        rank_population(&mut pool, single_objective);
        population = cull_population(pool, population_size, single_objective, rng);

        let current_hypervolume =
            compute_hypervolume(&population, &reference_point, single_objective);

        // Mirrors Python: if store and (idx + 1) % store_interval == 0
        if store && (idx + 1) % store_interval == 0 {
            generation_stats.push(GenerationStats::capture(data, idx + 1, &population));
        }

        // Mirrors Python's early termination. Every generation, the
        // hypervolume of the first front (see compute_hypervolume; minus the
        // mean fitness for a single objective) is compared with a target,
        // starting at −∞. If it exceeds the target (and, with several
        // objectives, is above 0), it becomes the best hypervolume, retries_used
        // is reset to 0 and the target moves to a fraction
        // improvement_threshold above it; otherwise retries_used is
        // incremented. Once idx >= min_iter, the run stops if
        // retries_used > retries.
        let mut improved = current_hypervolume > target_hypervolume;
        if !single_objective {
            improved = improved && current_hypervolume > 0.0;
        }

        if improved {
            best_hypervolume = current_hypervolume;
            retries_used = 0;
            // abs(): the single-objective measure is usually negative
            target_hypervolume =
                current_hypervolume + improvement_threshold * current_hypervolume.abs();
        } else {
            retries_used += 1;
        }

        if idx >= min_iter {
            converged = retries_used > retries;
        }

        if let Some(writer) = progress.as_mut() {
            writer.iteration(idx + 1, current_hypervolume, best_hypervolume, retries_used);
        }

        if converged {
            break;
        }
    }

    bar.finish();

    if let Some(writer) = progress.as_mut() {
        writer.end(if converged { "converged" } else { "max_iter" });
    }

    OptimizeResult {
        population,
        generation_stats,
    }
}
