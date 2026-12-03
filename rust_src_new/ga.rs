// =============================================================================
// ga.rs — Genetic algorithm operators: generate, cross, mutate.
//
// All operators work on integer-indexed gene arrays (Vec<usize>) rather than
// the Python string-keyed dicts, eliminating hash-map overhead per operator.
//
// Successor encoding:
//   successors[trip_idx] < n_trips  → another trip
//   successors[trip_idx] >= n_trips → depot sentinel
//
// Mirrors Solution.generate() / cross() / mutate() in
// src_new/optimization/solution.py. Crossover and mutation are separate
// operators (Python's Network.cross_population / mutate_population).
// =============================================================================

use rand::Rng;
use rand::seq::SliceRandom;
use rand::distributions::{WeightedIndex, Distribution};
use rand_distr::Dirichlet;
use std::collections::HashSet;

use crate::types::*;

// ---------------------------------------------------------------------------
// pick_weighted
//
// Weighted choice of one item from `items`, where `weight(item)` gives each
// item's (unnormalised) weight. Returns None for an empty list.
//
// Mirrors one list of Python's pick_one_from_each_weighted(): a uniform draw
// in [0, total) selects the first item whose cumulative weight exceeds it,
// clamped to the last item (which also covers an all-zero weight list).
// ---------------------------------------------------------------------------

pub(crate) fn pick_weighted<R: Rng>(items: &[usize], weights: &[f64], rng: &mut R) -> Option<usize> {
    if items.is_empty() {
        return None;
    }

    let total: f64 = items.iter().map(|&i| weights[i]).sum();
    let target = rng.gen::<f64>() * total;

    let mut cumulative = 0.0;
    for &item in items {
        cumulative += weights[item];
        if cumulative > target {
            return Some(item);
        }
    }

    items.last().copied()
}

// ---------------------------------------------------------------------------
// Dirichlet sampling
//
// Python's _generate_vehicle_type / _generate_supply_type / _generate_depot
// each draw a concentration
//     alpha = exp(uniform(log(alpha_min), log(alpha_max)))
// and then probabilities p = rng.dirichlet(full(m, alpha)).
// alpha_min and alpha_max are the dirichlet_alpha_min / dirichlet_alpha_max
// arguments of RustNetwork.cold_start() (validated there: 0 < min <= max;
// defaults 0.05 and 0.5 as in Python's Network.cold_start()), passed down
// through nsga2::cold_start().
//
// Uses rand_distr's Dirichlet (0.4.3+ handles small alpha without NaNs).
// rand_distr requires at least two categories, so m <= 1 is handled
// directly: one category always gets probability 1.
// ---------------------------------------------------------------------------

/// Draws alpha log-uniformly from [alpha_min, alpha_max], then a symmetric
/// Dirichlet sample of length m. Mirrors the two-line pattern in Python's
/// _generate_* methods. (An inclusive range is used so that min == max is
/// allowed and gives a fixed alpha.)
fn random_dirichlet<R: Rng>(m: usize, alpha_min: f64, alpha_max: f64, rng: &mut R) -> Vec<f64> {
    let ln_alpha = rng.gen_range(alpha_min.ln()..=alpha_max.ln());
    if m < 2 {
        return vec![1.0; m];
    }
    Dirichlet::new_with_size(ln_alpha.exp(), m)
        .expect("alpha > 0 and m >= 2")
        .sample(rng)
}

// ---------------------------------------------------------------------------
// generate_successors_random
//
// Mirrors Python's Solution._generate_successors(): shuffle trip indices. For
// each trip in that order, pick a uniformly random valid successor from
// trip_adj that hasn't already been claimed as a target, or the depot
// sentinel. This prevents "forking" (two trips leading to the same trip).
// ---------------------------------------------------------------------------

fn generate_successors_random<R: Rng>(data: &NetworkData, rng: &mut R) -> Vec<usize> {
    let n = data.n_trips;
    let mut successors = vec![data.depot_sentinel(); n];
    let mut claimed_targets: HashSet<usize> = HashSet::new();

    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(rng);

    for &src in &order {
        let mut candidates: Vec<usize> = data.trip_adj[src]
            .iter()
            .copied()
            .filter(|t| !claimed_targets.contains(t))
            .collect();
        candidates.push(data.depot_sentinel());

        let target = candidates[rng.gen_range(0..candidates.len())];

        successors[src] = target;
        if target < n {
            claimed_targets.insert(target);
        }
    }

    successors
}

// ---------------------------------------------------------------------------
// generate_successors_greedy
//
// Mirrors Python's Solution._generate_successors_greedy(): shuffle trip
// indices. For each trip in that order, take the unclaimed successor from
// trip_adj with the earliest scheduled start; the depot sentinel (cost inf)
// is chosen only when no unclaimed successor remains. Ties on start time go
// to the first such successor in trip_adj order.
// ---------------------------------------------------------------------------

fn generate_successors_greedy<R: Rng>(data: &NetworkData, rng: &mut R) -> Vec<usize> {
    let n = data.n_trips;
    let mut successors = vec![data.depot_sentinel(); n];
    let mut claimed_targets: HashSet<usize> = HashSet::new();

    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(rng);

    for &src in &order {
        let mut best: Option<usize> = None;
        for &t in &data.trip_adj[src] {
            if claimed_targets.contains(&t) {
                continue;
            }
            match best {
                Some(b) if data.trips[t].start >= data.trips[b].start => {}
                _ => best = Some(t),
            }
        }

        if let Some(target) = best {
            successors[src] = target;
            claimed_targets.insert(target);
        }
    }

    successors
}

// ---------------------------------------------------------------------------
// generate_solution
//
// Builds random gene arrays for one Solution. Mirrors Python's
// Solution.generate(), in the same order (vehicle type, supply type, depot,
// then successors):
//
// Vehicle type (_generate_vehicle_type): draw one Dirichlet probability per
//   vehicle type for this solution (random_dirichlet), then pick each trip's
//   vehicle type from its allowed types using those weights.
//
// Supply type (_generate_supply_type): draw one Dirichlet probability per
//   supply type for this solution, then pick each trip's supply type from the
//   supply types compatible with that trip's chosen vehicle type, using those
//   weights.
//
// Depot (_generate_depot): draw one Dirichlet probability per depot for this
//   solution, then sample each trip's depot from that distribution. The
//   network depot probabilities are not used here (they still are in mutate).
//
// Each of the three draws its own Dirichlet concentration alpha, log-uniformly
// within [dirichlet_alpha_min, dirichlet_alpha_max].
//
// Successors: generate_successors_greedy when `greedy` is true (Python's
//   default), otherwise generate_successors_random.
// ---------------------------------------------------------------------------

pub fn generate_solution<R: Rng>(
    data:                &NetworkData,
    greedy:              bool,
    dirichlet_alpha_min: f64,
    dirichlet_alpha_max: f64,
    rng:                 &mut R,
) -> Solution {
    let n = data.n_trips;

    // ---- vehicle_type ------------------------------------------------------
    // Trips with no allowed vehicle type fall back to type 0 (Python would
    // store None and fail later).
    let vt_weights = random_dirichlet(data.n_vehicle_types, dirichlet_alpha_min, dirichlet_alpha_max, rng);

    let mut vehicle_type = vec![0usize; n];
    for i in 0..n {
        vehicle_type[i] = pick_weighted(&data.trip_vehicle_types[i], &vt_weights, rng).unwrap_or(0);
    }

    // ---- supply_type -------------------------------------------------------
    // Only supply types compatible with the trip's vehicle type are eligible.
    // A vehicle type with no supply types falls back to supply type 0 (Python
    // would store None and fail later).
    let st_weights = random_dirichlet(data.n_supply_types, dirichlet_alpha_min, dirichlet_alpha_max, rng);

    let mut supply_type = vec![0usize; n];
    for i in 0..n {
        let compatible = &data.vehicle_types[vehicle_type[i]].supply_type_indices;
        supply_type[i] = pick_weighted(compatible, &st_weights, rng).unwrap_or(0);
    }

    // ---- depot -------------------------------------------------------------
    let depot_weights = random_dirichlet(data.n_depots, dirichlet_alpha_min, dirichlet_alpha_max, rng);

    let depot_dist = WeightedIndex::new(&depot_weights)
        .expect("there must be at least one depot");

    let mut depot = vec![0usize; n];
    for i in 0..n {
        depot[i] = depot_dist.sample(rng);
    }

    // ---- successors --------------------------------------------------------
    let successors = if greedy {
        generate_successors_greedy(data, rng)
    } else {
        generate_successors_random(data, rng)
    };

    let mut sol = Solution::new(n, data.n_depots, data.objectives.len());
    sol.successors   = successors;
    sol.vehicle_type = vehicle_type;
    sol.supply_type  = supply_type;
    sol.depot        = depot;
    sol
}

// ---------------------------------------------------------------------------
// integrate_gene
//
// Inserts the link source → target into a successor/predecessor pair,
// resolving conflicts exactly as the integration loop shared by Python's
// Solution.cross() and Solution.mutate():
//
//   conflict_target = successors.pop(source, None)
//   predecessors.pop(conflict_target, None)
//   conflict_source = predecessors.pop(target, None)
//   successors.pop(conflict_source, None)
//   successors[source] = target
//   predecessors[target] = source
//   if conflict_target in trips._adj.get(conflict_source, []):
//       successors[conflict_source] = conflict_target
//       predecessors[conflict_target] = conflict_source
//
// succ[i] = None means "no entry"; Some(n_trips) is the depot sentinel.
// pred is indexed by trip only (the depot never needs a predecessor entry).
// ---------------------------------------------------------------------------

fn integrate_gene(
    data:   &NetworkData,
    succ:   &mut [Option<usize>],
    pred:   &mut [Option<usize>],
    source: usize,
    target: usize,
) {
    let n = data.n_trips;

    let conflict_target = succ[source].take();
    if let Some(ct) = conflict_target {
        if ct < n {
            pred[ct] = None;
        }
    }

    let conflict_source = pred[target].take();
    if let Some(cs) = conflict_source {
        succ[cs] = None;
    }

    succ[source] = Some(target);
    pred[target] = Some(source);

    // Reconnect the displaced pair if that link is valid in the trip graph.
    if let (Some(cs), Some(ct)) = (conflict_source, conflict_target) {
        if ct < n && data.trip_adj[cs].contains(&ct) {
            succ[cs] = Some(ct);
            pred[ct] = Some(cs);
        }
    }
}

// ---------------------------------------------------------------------------
// cross
//
// Crossover operator producing one child. Mirrors Python's Solution.cross():
//
// 1. Copy the parent's trip→trip successor links (depot targets dropped).
// 2. Each of the partner's trip→trip links is contributed with probability
//    crossover_probability.
// 3. Integrate contributed links with integrate_gene().
// 4. Trips left without a successor go to the depot sentinel.
// 5. vehicle_type, depot and supply_type genes are copied from the parent,
//    and for each trip are taken together from the partner with probability
//    crossover_probability.
// ---------------------------------------------------------------------------

pub fn cross<R: Rng>(
    data:                  &NetworkData,
    parent:                &Solution,
    partner:               &Solution,
    crossover_probability: f64,
    rng:                   &mut R,
) -> Solution {
    let n = data.n_trips;

    // ---- Step 1: Copy the parent's trip→trip links ---------------------------
    let mut succ: Vec<Option<usize>> = parent.successors.iter()
        .map(|&s| if s < n { Some(s) } else { None })
        .collect();

    let mut pred: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        if let Some(s) = succ[i] {
            pred[s] = Some(i);
        }
    }

    // ---- Step 2: Select partner links to contribute ------------------------
    let partner_links: Vec<(usize, usize)> = (0..n)
        .filter(|&i| partner.successors[i] < n)
        .map(|i| (i, partner.successors[i]))
        .collect();

    let rn_crossover: Vec<f64> = (0..partner_links.len()).map(|_| rng.gen::<f64>()).collect();

    // ---- Step 3: Integrate the contribution --------------------------------
    for (k, &(source, target)) in partner_links.iter().enumerate() {
        if rn_crossover[k] <= crossover_probability {
            integrate_gene(data, &mut succ, &mut pred, source, target);
        }
    }

    // ---- Step 4: Fill gaps with the depot sentinel -------------------------
    let successors: Vec<usize> = succ.iter()
        .map(|s| s.unwrap_or(data.depot_sentinel()))
        .collect();

    // ---- Step 5: vehicle_type / depot / supply_type crossover --------------
    let mut vehicle_type = parent.vehicle_type.clone();
    let mut supply_type  = parent.supply_type.clone();
    let mut depot        = parent.depot.clone();

    let rn: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();
    for i in 0..n {
        if rn[i] <= crossover_probability {
            vehicle_type[i] = partner.vehicle_type[i];
            depot[i]        = partner.depot[i];
            supply_type[i]  = partner.supply_type[i];
        }
    }

    let mut child = Solution::new(n, data.n_depots, data.objectives.len());
    child.successors   = successors;
    child.vehicle_type = vehicle_type;
    child.supply_type  = supply_type;
    child.depot        = depot;
    child
}

// ---------------------------------------------------------------------------
// mutate
//
// In-place mutation operator. Mirrors Python's Solution.mutate():
//
// 1. Each trip is selected with probability mutation_probability / 2; each
//    selected trip gets a uniformly random successor from trip_adj (trips
//    with no successors are skipped), integrated with integrate_gene(). The
//    probability is halved because one successor mutation tends to change
//    two links.
// 2. Trips left without a successor go to the depot sentinel.
// 3. For each trip, with probability mutation_probability, the vehicle_type
//    and supply_type genes are resampled together; independently, with
//    probability mutation_probability, the depot gene is resampled:
//      depot        — from the network depot probabilities
//      vehicle_type — from the trip's allowed types, weighted by the network
//                     vehicle type probabilities
//      supply_type  — from that vehicle type's supply types, weighted by the
//                     network supply type probabilities
//    A gene with nothing to choose from is left unchanged.
// ---------------------------------------------------------------------------

pub fn mutate<R: Rng>(
    data:                 &NetworkData,
    solution:             &mut Solution,
    mutation_probability: f64,
    rng:                  &mut R,
) {
    let n = data.n_trips;

    // ---- Step 1: Successor mutation -----------------------------------------
    let mut succ: Vec<Option<usize>> = solution.successors.iter().map(|&s| Some(s)).collect();

    let mut pred: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let s = solution.successors[i];
        if s < n {
            pred[s] = Some(i);
        }
    }

    let rn_mutation: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();

    let selected_sources: Vec<usize> = (0..n)
        .filter(|&i| rn_mutation[i] <= mutation_probability / 2.0)
        .collect();

    // pick_one_from_each: uniform choice among each selected trip's successors
    let mut selected_targets: Vec<Option<usize>> = Vec::with_capacity(selected_sources.len());
    for &source in &selected_sources {
        let candidates = &data.trip_adj[source];
        if candidates.is_empty() {
            selected_targets.push(None);
        } else {
            selected_targets.push(Some(candidates[rng.gen_range(0..candidates.len())]));
        }
    }

    for (&source, &target) in selected_sources.iter().zip(&selected_targets) {
        if let Some(target) = target {
            integrate_gene(data, &mut succ, &mut pred, source, target);
        }
    }

    // ---- Step 2: Fill gaps with the depot sentinel -------------------------
    for i in 0..n {
        solution.successors[i] = succ[i].unwrap_or(data.depot_sentinel());
    }

    // ---- Step 3: depot / vehicle_type / supply_type mutation ---------------
    let depot_dist = WeightedIndex::new(&data.depot_probabilities)
        .expect("depot probabilities must be non-empty, non-negative and not all zero");

    let mut selected_depot: Vec<usize> = Vec::with_capacity(n);
    for _ in 0..n {
        selected_depot.push(depot_dist.sample(rng));
    }

    let mut selected_vehicle_type: Vec<Option<usize>> = Vec::with_capacity(n);
    for i in 0..n {
        selected_vehicle_type.push(
            pick_weighted(&data.trip_vehicle_types[i], &data.vt_probabilities, rng)
        );
    }

    let mut selected_supply_type: Vec<Option<usize>> = Vec::with_capacity(n);
    for i in 0..n {
        let choice = match selected_vehicle_type[i] {
            Some(vt_idx) => pick_weighted(
                &data.vehicle_types[vt_idx].supply_type_indices,
                &data.st_probabilities,
                rng,
            ),
            None => None,
        };
        selected_supply_type.push(choice);
    }

    // Separate draws: one for vehicle/supply type, one for depot
    let rn_type:  Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();
    let rn_depot: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();

    for i in 0..n {
        if rn_type[i] <= mutation_probability {
            if let Some(vt_idx) = selected_vehicle_type[i] {
                solution.vehicle_type[i] = vt_idx;
            }
            if let Some(st_idx) = selected_supply_type[i] {
                solution.supply_type[i] = st_idx;
            }
        }
        if rn_depot[i] <= mutation_probability {
            solution.depot[i] = selected_depot[i];
        }
    }
}
