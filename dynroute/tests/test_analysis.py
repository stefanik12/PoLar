"""Statistics of §5 (dynroute/analysis.py: Tables 3a, 3b, 4 and Appendix G), against independent references
(scikit-learn, scipy, numpy) and small hand-computed cases, plus the documented 'as it ran' departures."""
import numpy as np
import pytest

from dynroute import analysis as A

sklearn_metrics = pytest.importorskip("sklearn.metrics")


def rng(seed=0):
    return np.random.default_rng(seed)


# ---- generic: AUC, unit rows, participation ratio, percentile CI -------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_auc_agrees_with_sklearn_on_random_scores_with_ties(seed):
    r = rng(seed)
    s, y = r.integers(0, 6, 200).astype(float), r.integers(0, 2, 200)
    assert A.auc(s, y) == pytest.approx(sklearn_metrics.roc_auc_score(y, s), abs=1e-12)


@pytest.mark.parametrize("scores, labels, expected", [
    ([.1, .2, .8, .9], [0, 0, 1, 1], 1.0),          # perfect separation
    ([.9, .8, .2, .1], [0, 0, 1, 1], 0.0),          # reversed
    ([.5, .5, .5, .5], [0, 1, 0, 1], 0.5),          # all ties count half
    ([.1, .4, .35, .8], [0, 0, 1, 1], 0.75),        # hand: 3 of the 4 (positive, negative) pairs ordered right
])
def test_auc_edge_cases(scores, labels, expected):
    assert A.auc(scores, labels) == pytest.approx(expected)


def test_auc_is_nan_when_a_class_is_empty():
    assert np.isnan(A.auc([1, 2, 3], [1, 1, 1])) and np.isnan(A.auc([1, 2], [0, 0]))


def test_unit_scales_rows_to_length_one_and_leaves_zero_rows_near_zero():
    X = A.unit(np.array([[3., 4.], [0., 0.]]))
    assert X[0] == pytest.approx([.6, .8]) and np.abs(X[1]).max() < 1e-6


@pytest.mark.parametrize("ev, pr", [([1, 1, 1, 1], 4), ([5, 0, 0], 1), ([2, 2, -3], 2), ([3, 1], 16 / 10)])
def test_participation_ratio_counts_effective_dimensions(ev, pr):
    """(sum ev)^2 / sum ev^2; negative eigenvalues (numerical noise) are clipped to 0."""
    assert A.participation_ratio(np.array(ev, float)) == pytest.approx(pr)


def test_ci_is_the_central_95_percent_percentile_interval():
    d = rng().normal(size=1000)
    assert A.ci(d) == pytest.approx(tuple(np.percentile(d, [2.5, 97.5])))


# ---- Table 4: distances to the reference cloud --------------------------------------------------------------------

@pytest.fixture
def cloud():
    r = rng(1)
    return r.normal(size=(200, 6)) @ np.diag([3, 2, 1.5, 1, .5, .2]) + 5


def test_reference_cloud_returns_mean_orthonormal_directions_and_their_variances(cloud):
    mu, V, lam = A.reference_cloud(cloud, k=4)
    ev = np.sort(np.linalg.eigvalsh(np.cov(cloud.T)))[::-1][:4]
    assert mu == pytest.approx(cloud.mean(0)) and V.T @ V == pytest.approx(np.eye(4), abs=1e-10)
    assert lam == pytest.approx(ev + 1e-6, rel=1e-9)


def test_mahalanobis_with_all_directions_equals_scipy(cloud):
    """With k = full dimension the whitened subspace distance is the ordinary Mahalanobis distance
    (covariance + 1e-6 on the diagonal)."""
    from scipy.spatial.distance import mahalanobis
    mu, V, lam = A.reference_cloud(cloud, k=6)
    X = rng(2).normal(size=(5, 6)) * 3 + 5
    VI = np.linalg.inv(np.cov(cloud.T) + 1e-6 * np.eye(6))
    assert A.mahalanobis(X, mu, V, lam) == pytest.approx([mahalanobis(x, mu, VI) for x in X], rel=1e-6)


def test_cosine_distance_is_one_minus_cosine_to_the_mean_in_the_full_space(cloud):
    """As it ran: cosine to the reference MEAN in all coordinates (not in the principal subspace)."""
    from scipy.spatial.distance import cosine
    mu = cloud.mean(0)
    X = rng(3).normal(size=(4, 6))
    assert A.cos_distance(X, mu) == pytest.approx([cosine(x, mu) for x in X], abs=1e-6)


def test_median_ci_is_deterministic_contains_the_median_and_shrinks_with_more_pairs():
    small, big = rng(4).normal(1, 1, 40), rng(4).normal(1, 1, 4000)
    lo, hi = A.median_ci(small)
    assert A.median_ci(small) == (lo, hi) and lo <= np.median(small) <= hi
    lo2, hi2 = A.median_ci(big, n_boot=500)
    assert hi2 - lo2 < hi - lo


def test_ood_pairs_reports_wrong_programs_further_when_they_are():
    """Wrong states pointing away from the reference mean: positive paired difference, every pair further,
    AUC 1 for the cosine metric."""
    r = rng(5)
    ref = r.normal(size=(100, 8)) + 10
    correct, wrong = ref[:20] + .01 * r.normal(size=(20, 8)), -ref[:20]
    out = A.ood_pairs(correct, wrong, ref, k=4)
    c = out["cosine"]
    assert c["delta"] > 0 and c["further"] == 1.0 and c["auc"] == 1.0 and c["ci"][0] > 0
    assert set(out) == {"cosine", "Mahalanobis"} and out["Mahalanobis"]["wrong"] > out["Mahalanobis"]["correct"]


def test_ood_orientation_turns_cosine_similarities_into_distances():
    row = {"cos_loop": .9, "maha_loop": 3.0}
    assert A._ood(row, "cos", "loop") == pytest.approx(.1) and A._ood(row, "maha", "loop") == 3.0


def test_loop_presence_shares_count_pairs_where_the_unsuccessful_program_is_further():
    rows = [dict(direction="break", maha_loop=5, maha_base=1), dict(direction="break", maha_loop=1, maha_base=2),
            dict(direction="fix", maha_loop=5, maha_base=1), dict(direction="fix", maha_loop=5, maha_base=1)]
    assert A.loop_presence_shares(rows, "maha") == {"break": .5, "fix": 0.0}


def test_unmatched_loop_auc_compares_looped_states_of_breaking_vs_fixing_cycles():
    rows = [dict(direction="break", cos_loop=.1), dict(direction="break", cos_loop=.2),
            dict(direction="fix", cos_loop=.9)]
    assert A.unmatched_loop_auc(rows, "cos") == 1.0      # breaking cycles further (lower similarity)


# ---- Table 3(a): what helpful programs are ------------------------------------------------------------------------

@pytest.mark.parametrize("path, kind", [([0, 1, 2], "full"), ([0, 1, 1, 2], "loop"), ([0, 2], "skip"), ([0, 0, 2], "mix")])
def test_program_kind(path, kind):
    assert A.program_kind(path, 3) == kind


def test_repair_rates_hand_case():
    """3 problems: standard right (2 valid), wrong with 1 valid, wrong with none."""
    r = A.repair_rates([(True, 2), (False, 1), (False, 0)])
    assert (r["standard"], r["repaired"], r["oracle"], r["valid"]) == (pytest.approx(1 / 3), .5, pytest.approx(2 / 3), 3)


def test_repeat_share_counts_loop_and_mix_programs():
    share, kinds = A.repeat_share([[0, 0, 1, 2], [0, 2], [0, 0, 2], [0, 1, 2]], 3)
    assert share == .5 and kinds == {"loop": 1, "skip": 1, "mix": 1, "full": 1}


@pytest.mark.parametrize("path, blocks", [
    ([0, 1, 2, 3], []),
    ([0, 1, 2, 1, 2, 3], [(1, 2, 2)]),                 # cycle [1,2] once more
    ([0, 1, 1, 1, 2], [(1, 1, 3)]),                    # layer 1 three times
    ([0, 1, 2, 3, 1, 2, 3, 4, 4, 5], [(1, 3, 2), (4, 1, 2)]),
    ([0, 1, 2, 1, 2, 1, 2, 3], [(1, 2, 3)]),
])
def test_loop_blocks_find_back_to_back_repeats(path, blocks):
    assert A.loop_blocks(path) == blocks and A.looped_layers(path) == {l for b in blocks for l in range(b[0], b[0] + b[1])}


def test_band_share_averages_per_layer_loop_rates_over_the_band():
    paths = [[0, 1, 1, 2], [0, 1, 2, 2], [0, 1, 2]]
    assert A.band_share(paths, [1, 2]) == pytest.approx((1 / 3 + 1 / 3) / 2)


def test_two_pass_share_counts_blocks_with_exactly_one_extra_pass():
    assert A.two_pass_share([[0, 1, 1, 2], [0, 1, 1, 1, 2]]) == .5


def test_accuracy_by_passes_averages_per_route_accuracy_of_loop_routes_only():
    """As it ran: every route whose type starts with 'loop' (also compound ones) is averaged per pass count."""
    routes = [dict(type="loop", count=2, n_correct=3, n=10), dict(type="loop2", count=2, n_correct=5, n=10),
              dict(type="loop", count=3, n_correct=1, n=4), dict(type="skip", count=2, n_correct=10, n=10)]
    assert A.accuracy_by_passes(routes) == {2: pytest.approx(.4), 3: .25}


def test_nnpu_with_pi_zero_learns_a_separable_problem_and_is_deterministic():
    pytest.importorskip("torch")
    r = rng(6)
    X = r.normal(size=(200, 5)).astype(np.float32)
    y = (X[:, 0] + .1 * r.normal(size=200) > 0).astype(np.float32)
    a = A.nnpu_auc(X[:150], y[:150], X[150:], y[150:], pi=0.0, epochs=60)
    b = A.nnpu_auc(X[:150], y[:150], X[150:], y[150:], pi=0.0, epochs=60)
    assert a[0] > .9 and a[1] >= round(a[0], 4) - 1e-9 and a[0] == b[0] and abs(a[2][0]) == max(abs(a[2]))


def test_nnpu_with_positive_prior_also_runs():
    pytest.importorskip("torch")
    r = rng(7)
    X = r.normal(size=(120, 3)).astype(np.float32)
    y = (X[:, 1] > 0).astype(np.float32)
    assert A.nnpu_auc(X[:80], y[:80], X[80:], y[80:], pi=.1, epochs=20)[0] > .8


def test_first_pass_cosines_compare_with_the_same_layers_first_write_and_skip_blocks_at_layer_0():
    D, t = 12, rng(8).normal(size=(12, 4))
    meta = [dict(id="p", b0=2, b1=3, block_len=2), dict(id="p", b0=0, b1=1, block_len=2)]
    C = np.array([t[3] - t[1], t[1] - t[0]])
    same, other = A.first_pass_cosines(C, meta, {"p": t}, D)
    u = t[11] - t[9]                                  # control span: L2 = (3 + 8) % 12 = 11, width 2
    assert same == [pytest.approx(1.0)] and other == [pytest.approx(C[0] @ u / np.linalg.norm(C[0]) / np.linalg.norm(u))]


def test_class_mean_cosine_of_identical_and_opposite_classes():
    C = np.array([[1., 0], [2., 0], [-1., 0], [-3., 0]])
    assert A.class_mean_cosine(C, np.array([1, 1, 0, 0], bool)) == pytest.approx(-1)
    assert A.class_mean_cosine(C[:2], np.array([1, 0], bool)) == pytest.approx(1)


def test_ridge_probe_equals_sklearn_pca_plus_ridge_without_intercept():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    r = rng(9)
    X, y = r.normal(size=(40, 10)), r.integers(0, 2, 40)
    Xt = r.normal(size=(7, 10))
    pca = PCA(n_components=6, svd_solver="full").fit(X)
    ref = Ridge(alpha=1e-2, fit_intercept=False).fit(pca.transform(X), y * 2.0 - 1).predict(pca.transform(Xt))
    assert A.ridge_probe(X, y, k=6)(Xt) == pytest.approx(ref, abs=1e-8)


def test_cv_auc_separable_problem_scores_one_and_is_deterministic():
    r = rng(10)
    y = np.array([0, 1] * 20)
    X = r.normal(size=(40, 6)) + 8 * y[:, None] * np.eye(6)[0]
    assert A.cv_auc(X, y) == 1.0 and A.cv_auc(X, y, perm=True) == A.cv_auc(X, y, perm=True)


def test_cv_auc_is_nan_when_no_fold_has_both_labels():
    assert np.isnan(A.cv_auc(np.ones((6, 2)), np.array([1, 1, 1, 1, 1, 0])))


def synthetic_cycles(n_items=4, per=40, H=12, shared=True, seed=11):
    """Per item `per` perturbations C; helpful ones point along a direction (shared across items or not)."""
    r = rng(seed)
    C, meta = [], []
    for i in range(n_items):
        d = np.eye(H)[0] if shared else np.eye(H)[i + 1]
        for j in range(per):
            fix = j % 2 == 0
            C.append(r.normal(size=H) + (3 if fix else -3) * d)
            meta.append(dict(id=f"p{i}", direction="fix" if fix else "break", b0=j % 8, block_len=1 + j % 3,
                             b1=(j % 8) + j % 3 + (16 if j % 4 < 2 else 0)))
    return np.array(C), meta


def test_by_problem_groups_rows_in_first_appearance_order():
    C, meta = synthetic_cycles(n_items=2, per=4)
    g = A.by_problem(C, meta)
    assert list(g) == ["p0", "p1"] and g["p0"][1].tolist() == [True, False, True, False]
    assert g["p0"][2][1].tolist() == [1, 2] and g["p0"][0].shape == (4, 12)


def test_within_problem_probe_separates_helpful_from_harmful_and_skips_small_problems():
    C, meta = synthetic_cycles()
    real, perm, geo = A.within_problem_probe(C, meta)
    assert len(real) == 4 and real.min() > .9 and abs(perm.mean() - .5) < .25
    C2, meta2 = synthetic_cycles(per=20)
    assert len(A.within_problem_probe(C2, meta2)[0]) == 0             # < 30 programs per problem


def test_size_and_depth_checks_on_a_direction_signal():
    """Helpful and harmful perturbations of equal norm distribution: norm AUC near .5; the direction transfers
    across depths."""
    C, meta = synthetic_cycles()
    norm, cross, same = A.size_and_depth_checks(C, meta)
    assert len(norm) == 4 and np.all(np.abs(norm - .5) < .3) and cross.min() > .9


def test_across_problem_auc_transfers_a_shared_direction_but_not_item_specific_ones():
    C, meta = synthetic_cycles()
    y, items = np.array([m["direction"] == "fix" for m in meta]), np.array([m["id"] for m in meta])
    assert A.across_problem_auc(C, y, items, k_pc=8, folds=4) > .9
    C2, meta2 = synthetic_cycles(shared=False)
    assert A.across_problem_auc(C2, y, items, k_pc=8, folds=4) < .75


# ---- Table 3(b): searching chains for the cycle's update ------------------------------------------------------------

def test_residualize_removes_a_shared_direction_fitted_out_of_fold():
    r = rng(12)
    items = np.repeat([f"p{i}" for i in range(10)], 5)
    C = r.normal(size=(50, 16)) * .1 + 5 * np.eye(16)[0]
    R = A.residualize(C, items, k_pc=1)
    assert np.linalg.norm(R, axis=1) == pytest.approx(np.ones(50)) and np.abs(R[:, 0]).mean() < .2


def test_residualize_keeps_unit_queries_when_a_fold_has_too_few_training_rows():
    C = rng(13).normal(size=(4, 6))
    assert A.residualize(C, np.array(["a", "b", "c", "d"]), k_pc=8) == pytest.approx(A.unit(A.unit(C)))


def test_best_match_finds_the_planted_update_and_reports_the_cosine_at_the_cycles_own_layer():
    """Chain states A (layers x anchors x H); the update between layers a and a+span at anchor t equals q."""
    r = rng(14)
    Ach = r.normal(size=(8, 5, 6))
    q = A.unit(r.normal(size=6))
    Ach[4, 3] = Ach[2, 3] + 10 * q                   # span 2 starting at layer 2, anchor 3
    S1, a, t, at_b0 = A.best_match(q, Ach, span=2, b0=2)
    assert (a, t) == (2, 3) and S1 == pytest.approx(1, abs=1e-6) and at_b0 == pytest.approx(S1)
    assert np.isnan(A.best_match(q, Ach, span=2, b0=6)[3])            # no start layer 6 for span 2 in 8 layers


def test_center_means_is_the_mean_unit_update_per_span_and_start_layer():
    Ach = np.zeros((3, 2, 2))
    Ach[1] = [[1, 0], [0, 2]]
    m = A.center_means([Ach], spans=[1])
    assert m[(1, 0)] == pytest.approx([.5, .5])


def test_best_match_centred_subtracts_the_mean_unit_update():
    Ach = rng(15).normal(size=(4, 3, 5))
    center = A.center_means([Ach], [1])
    q = A.unit(np.ones(5))
    U = np.stack([A.unit(Ach[a + 1] - Ach[a]) - center[(1, a)] for a in range(3)])
    cos = (U @ q) / (np.linalg.norm(U, axis=-1) + 1e-8)
    assert A.best_match(q, Ach, 1, 0, center)[0] == pytest.approx(cos.max())


def test_offset_fields_are_differences_of_frequencies():
    """As it ran: at0_excess = [landed on own block] - share of permuted searches that did (not cosines)."""
    rows = A.offset_fields([dict(offset=0, perm_offsets=[0, 1, 2, 3], S1=.5, S1_perm=.2),
                            dict(offset=1, perm_offsets=[], S1=.4, S1_perm=None)])
    assert rows[0]["at0_excess"] == pytest.approx(.75) and rows[0]["S1_excess"] == pytest.approx(.3)
    assert rows[1]["at0_excess"] is None and rows[1]["S1_excess"] is None


def test_cluster_mean_ci_averages_problem_means_and_is_deterministic():
    rows = [dict(id="a", x=1.0), dict(id="a", x=3.0), dict(id="b", x=0.0), dict(id="c", x=None)]
    m, (lo, hi), n = A.cluster_mean_ci(rows, "x", n_boot=500)
    assert (m, n) == (1.0, 2) and lo <= m <= hi and A.cluster_mean_ci(rows, "x", n_boot=500) == (m, (lo, hi), n)


def test_success_contrast_pooled_vs_within_problem():
    rows = [dict(id="a", cot_correct=True, x=1.0), dict(id="a", cot_correct=False, x=0.0),
            dict(id="b", cot_correct=True, x=5.0), dict(id="c", cot_correct=False, x=2.0)]
    pooled, _, n_pooled = A.success_contrast(rows, "x", paired=False, n_boot=200)
    paired, _, n_paired = A.success_contrast(rows, "x", paired=True, n_boot=200)
    assert pooled == pytest.approx((1 + 5) / 2 - (0 + 2) / 2) and n_pooled == 3
    assert paired == pytest.approx(1.0) and n_paired == 1


def test_helpful_minus_harmful_differences_within_items_and_ignores_layer_0_blocks():
    rows = [dict(id="a", direction="fix", b0=1, at0_excess=.5), dict(id="a", direction="break", b0=2, at0_excess=.1),
            dict(id="b", direction="fix", b0=1, at0_excess=.2), dict(id="b", direction="break", b0=1, at0_excess=.4),
            dict(id="b", direction="fix", b0=0, at0_excess=9.0), dict(id="c", direction="fix", b0=1, at0_excess=1.0)]
    est, (lo, hi), n = A.helpful_minus_harmful(rows, n_boot=200)
    assert est == pytest.approx(((.5 - .1) + (.2 - .4)) / 2) and n == 2 and lo <= est <= hi


def test_dimension_summaries_of_rank_one_and_isotropic_data():
    r = rng(16)
    one = np.outer(r.normal(size=300), r.normal(size=20))
    pr, s1, s5 = A.full_dims(one)
    assert pr == pytest.approx(1, abs=1e-6) and s1 == pytest.approx(1) and s5 == pytest.approx(1)
    iso = r.normal(size=(5000, 10))
    assert A.full_dims(iso)[0] == pytest.approx(10, rel=.05)


def test_top_block_dims_restricts_to_the_highest_energy_coordinates():
    """As it ran: the '≈9.5 effective dimensions' is the top-1122-coordinate block, not all coordinates."""
    r = rng(17)
    C = np.concatenate([r.normal(size=(400, 3)) * 10, r.normal(size=(400, 50)) * .01], 1)
    assert A.top_block_dims(C, K=3) == pytest.approx(A.full_dims(C[:, :3]))


def test_top_coordinate_overlap_of_identical_problems_is_k_and_chance_is_k_squared_over_dim():
    r = rng(18)
    base = r.normal(size=(1, 100)) ** 2
    C = np.repeat(base, 6, 0) * (1 + .001 * r.normal(size=(6, 100)))
    ov, chance = A.top_coordinate_overlap(C, np.array(["a", "a", "a", "b", "b", "b"]), K=10)
    assert ov == pytest.approx(10, abs=1) and chance == 1.0


def test_prompt_cosines_match_cycles_by_item_start_and_width():
    ma = [dict(id="a", b0=1, block_len=2), dict(id="b", b0=0, block_len=1)]
    mb = [dict(id="b", b0=0, block_len=1), dict(id="a", b0=1, block_len=2), dict(id="c", b0=0, block_len=1)]
    Ca, Cb = np.array([[1., 0], [0, 1]]), np.array([[0., -2], [3, 0], [1, 1]])
    assert A.prompt_cosines(Ca, ma, Cb, mb) == [pytest.approx(1), pytest.approx(-1)]


def test_unit1_returns_none_for_a_near_zero_vector():
    assert A._unit1(np.zeros(3)) is None and A._unit1(np.array([0., 2])) == pytest.approx([0, 1])


def test_decision_point_alignment_finds_aligned_axes_against_an_item_mismatched_null():
    """Three items; each item's fix-minus-break axis and its chains' correct-minus-wrong axis are the same basis
    vector e_i, other items use other vectors: excess cosine 1 at every anchor and at the divergence anchor."""
    H, layers, kinds = 4, 4, ["off0", "off4"]
    C, meta, manifest, arrays, branch = [], [], [], {}, {}
    for i in range(3):
        e = np.eye(H)[i]
        C += [e, -e]
        meta += [dict(id=f"p{i}", b1=1, direction="fix"), dict(id=f"p{i}", b1=1, direction="break")]
        for cont, ok in ((0, True), (1, False)):
            key = f"p{i}-{cont}"
            arr = np.zeros((layers, len(kinds), H))
            if ok:
                arr[2] = e                                   # layer b1 + 1 = 2
            arrays[key] = arr
            manifest.append(dict(key=key, pid=f"p{i}", chain=0, split=0, cont=cont, correct=ok, anchor_kind=kinds))
            branch[(f"p{i}", 0, 0, cont)] = [1, 2, 3 + cont, 4]      # continuations differ at token 2 -> anchor off4
    out = A.decision_point_alignment(np.array(C), meta, manifest, arrays.__getitem__, branch)
    assert set(out) == {"off0", "off4", "div"}
    for v in out.values():
        assert v["excess"] == pytest.approx(1.0) and v["items"] == 3 and v["cases"] == 3
