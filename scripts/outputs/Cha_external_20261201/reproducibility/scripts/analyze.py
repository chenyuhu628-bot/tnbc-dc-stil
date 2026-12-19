"""Frozen, patient-level external direction checks (English reproduction).

No annotation or parameter fitting is performed here. Cha associations require
an outcome-blind identity_decision.json containing the Boolean `passed: true`.
See analysis_plan.md for scope and the pragmatic reporting/coverage thresholds.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata

SEED = 20261201
N_BOOT = 20000
N_PERM = 100000


def ratio(a, b):
    """Exact captured fraction, retaining zeros; 0/0 stays missing."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a + b
    return np.divide(a, d, out=np.full(a.shape, np.nan), where=d > 0)


def wilson(a, d):
    """95% Wilson intervals: capture-count precision only, not identity error."""
    a, d = np.asarray(a, float), np.asarray(d, float)
    z = 1.959963984540054
    p = np.divide(a, d, out=np.full(a.shape, np.nan), where=d > 0)
    safe_d = np.where(d > 0, d, np.nan)
    center = (p + z*z/(2*safe_d))/(1+z*z/safe_d)
    half = z*np.sqrt(p*(1-p)/safe_d+z*z/(4*safe_d**2))/(1+z*z/safe_d)
    return np.maximum(0, center-half), np.minimum(1, center+half)


def row_correlation(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc, yc = x-x.mean(axis=-1, keepdims=True), y-y.mean(axis=-1, keepdims=True)
    denominator = np.sqrt((xc*xc).sum(axis=-1)*(yc*yc).sum(axis=-1))
    numerator = (xc*yc).sum(axis=-1)
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def rho(x, y):
    return float(row_correlation(rankdata(x), rankdata(y)))


def estimate(frame, cohort, setting, fraction, seed, min_n=6, min_unique=3):
    """Bootstrap paired patient rows; permutation tests patient exchangeability."""
    data = frame.dropna(subset=[fraction, 'pathology_stil_pct']).copy()
    x = data[fraction].to_numpy(float)
    y = data.pathology_stil_pct.to_numpy(float)
    result = dict(cohort=cohort, setting=setting, n=len(data),
                  patient_ids=';'.join(data['sample'].astype(str)),
                  unique_fraction=len(np.unique(x)), unique_stil=len(np.unique(y)),
                  rho=np.nan, ci95_low=np.nan, ci95_high=np.nan,
                  bootstrap_n=N_BOOT, bootstrap_undefined=np.nan,
                  bootstrap_undefined_fraction=np.nan, ci_reliable=False,
                  permutation_n=N_PERM, permutation_extreme=np.nan,
                  permutation_p_two_sided=np.nan, seed=seed,
                  status='insufficient_coverage_or_variation',
                  loo_min=np.nan, loo_max=np.nan)
    if len(data) < min_n or len(np.unique(x)) < min_unique or len(np.unique(y)) < min_unique:
        return result, []
    observed = rho(x, y)
    rng_boot, rng_perm = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    boot = []
    for start in range(0, N_BOOT, 2000):
        idx = rng_boot.integers(0, len(data), size=(min(2000, N_BOOT-start), len(data)))
        boot.append(row_correlation(rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)))
    boot = np.concatenate(boot)
    valid = np.isfinite(boot)
    undefined = int((~valid).sum())
    lower, upper = np.quantile(boot[valid], [0.025, 0.975])
    rx, ry = rankdata(x), rankdata(y)
    extreme = 0
    for start in range(0, N_PERM, 5000):
        m = min(5000, N_PERM-start)
        permuted = rng_perm.permuted(np.broadcast_to(ry, (m, len(data))).copy(), axis=1)
        stat = row_correlation(np.broadcast_to(rx, permuted.shape), permuted)
        extreme += int(np.count_nonzero(np.abs(stat) >= abs(observed)-1e-12))
    leave_one_out = []
    for j, patient in enumerate(data['sample']):
        keep = np.arange(len(data)) != j
        value = rho(x[keep], y[keep])
        leave_one_out.append(dict(cohort=cohort, setting=setting,
                                  omitted_patient=patient, n_remaining=len(data)-1, rho=value))
    loo = np.array([v['rho'] for v in leave_one_out])
    result.update(rho=observed, ci95_low=float(lower), ci95_high=float(upper),
                  bootstrap_undefined=undefined, bootstrap_undefined_fraction=undefined/N_BOOT,
                  ci_reliable=bool(undefined/N_BOOT <= .05), permutation_extreme=extreme,
                  permutation_p_two_sided=(extreme+1)/(N_PERM+1),
                  status='estimated' if undefined/N_BOOT <= .05 else 'estimated_bootstrap_unstable',
                  loo_min=float(np.nanmin(loo)), loo_max=float(np.nanmax(loo)))
    return result, leave_one_out


def check_counts(table, columns):
    for col in columns:
        v = pd.to_numeric(table[col], errors='raise')
        if not np.all(np.isfinite(v)) or not np.all(v >= 0) or not np.all(v == np.floor(v)):
            raise ValueError(f'{col} must contain finite nonnegative integer counts')
        table[col] = v.astype(np.int64)


def add_fractions(table):
    table['target_denominator'] = table.pDC + table.cDC2
    table['pDC_fraction'] = ratio(table.pDC, table.cDC2)
    table['capture_wilson95_low'], table['capture_wilson95_high'] = wilson(table.pDC, table.target_denominator)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--counts', type=Path, required=True, help='Outcome-blind patient_counts.tsv')
    ap.add_argument('--pairs', type=Path, required=True, help='Cha_TNBC_GEO_pairs.tsv')
    ap.add_argument('--identity-decision', type=Path, required=True)
    ap.add_argument('--biokey', type=Path, help='Optional unchanged BioKey_pair_counts.tsv')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    decision = json.loads(args.identity_decision.read_text(encoding='utf-8-sig'))
    if decision.get('passed') is not True:
        raise RuntimeError('Identity gate did not pass. No pathology join or Cha association was performed.')
    counts = pd.read_csv(args.counts, sep='\t')
    pairs = pd.read_csv(args.pairs, sep='\t')
    required_counts = ['pDC', 'cDC2', 'pDC_conf05', 'cDC2_conf05']
    check_counts(counts, required_counts)
    if counts['sample'].duplicated().any() or pairs['sample'].duplicated().any():
        raise ValueError('Repeated patient/sample key')
    if len(counts) != 10 or len(pairs) != 10 or set(counts['sample']) != set(pairs['sample']):
        raise ValueError('Exactly the ten frozen Cha patients must be present in both inputs')
    if not np.all(counts.pDC_conf05 <= counts.pDC) or not np.all(counts.cDC2_conf05 <= counts.cDC2):
        raise ValueError('Confidence-filtered count exceeds corresponding top-label count')
    # Select pathology explicitly to prevent duplicate/accession columns in count outputs.
    patients = counts.merge(pairs[['sample', 'GSM', 'pathology_stil_pct']],
                            on='sample', how='inner', validate='one_to_one', suffixes=('', '_pathology'))
    if not np.isfinite(patients.pathology_stil_pct).all() or not patients.pathology_stil_pct.between(0, 100).all():
        raise ValueError('Invalid pathology percentage')
    patients = add_fractions(patients)
    patients['target_denominator_conf05'] = patients.pDC_conf05 + patients.cDC2_conf05
    patients['pDC_fraction_conf05'] = ratio(patients.pDC_conf05, patients.cDC2_conf05)
    patients['conf05_capture_wilson95_low'], patients['conf05_capture_wilson95_high'] = wilson(patients.pDC_conf05, patients.target_denominator_conf05)
    patients['primary_eligible'] = patients.target_denominator >= 10
    patients['all_nonzero_eligible'] = patients.target_denominator > 0
    patients['denominator20_eligible'] = patients.target_denominator >= 20
    patients['confidence05_eligible'] = patients.target_denominator_conf05 >= 10
    patients['confidence05_missing_in_primary'] = patients.primary_eligible & patients.pDC_fraction_conf05.isna()
    settings = [('primary_d_ge10', patients.primary_eligible, 'pDC_fraction'),
                ('sensitivity_all_d_gt0', patients.all_nonzero_eligible, 'pDC_fraction'),
                ('sensitivity_d_ge20', patients.denominator20_eligible, 'pDC_fraction'),
                ('sensitivity_conf05_d_ge10', patients.confidence05_eligible, 'pDC_fraction_conf05')]
    results, loo = [], []
    for j, (setting, keep, fraction) in enumerate(settings):
        result, diagnostic = estimate(patients.loc[keep], 'Cha_Asan', setting, fraction, SEED+j)
        results.append(result)
        loo.extend(diagnostic)
    args.out.mkdir(parents=True, exist_ok=True)
    patients.to_csv(args.out/'Cha_patient_results.tsv', sep='\t', index=False, na_rep='NA')
    # Original primary patients are unchanged here; failed confidence coverage is explicit.
    patients.loc[patients.primary_eligible].to_csv(args.out/'Cha_confidence_on_primary_patients.tsv', sep='\t', index=False, na_rep='NA')
    if args.biokey:
        bio = pd.read_csv(args.biokey, sep='\t')
        check_counts(bio, ['pDC', 'cDC2', 'total_DC'])
        bio = bio.rename(columns={'donor_id': 'sample', 'sTIL_core_pct': 'pathology_stil_pct'})
        if bio['sample'].duplicated().any() or len(bio) != 7 or int((bio.total_DC >= 20).sum()) != 5:
            raise ValueError('BioKey must retain its original seven patients and five total_DC>=20 subset')
        expected = {'BIOKEY_2','BIOKEY_3','BIOKEY_10','BIOKEY_15','BIOKEY_16','BIOKEY_19','BIOKEY_27'}
        expected_subset = expected - {'BIOKEY_3', 'BIOKEY_10'}
        if set(bio['sample']) != expected or set(bio.loc[bio.total_DC >= 20, 'sample']) != expected_subset:
            raise ValueError('BioKey membership differs from the archived analysis')
        bio = add_fractions(bio)
        bio.to_csv(args.out/'BioKey_patient_results.tsv', sep='\t', index=False, na_rep='NA')
        # BioKey is an existing analysis. Its five-patient sensitivity is preserved,
        # not excluded by the newly frozen Cha n>=6 rule or target-denominator rule.
        for j, (setting, keep) in enumerate([('original_all7', np.ones(len(bio), bool)),
                                            ('original_total_DC_ge20_n5', bio.total_DC >= 20)]):
            result, diagnostic = estimate(bio.loc[keep], 'BioKey_original_Chen_labels', setting,
                                           'pDC_fraction', SEED+100+j, min_n=3, min_unique=2)
            results.append(result)
            loo.extend(diagnostic)
    pd.DataFrame(results).to_csv(args.out/'external_associations.tsv', sep='\t', index=False, na_rep='NA')
    pd.DataFrame(loo, columns=['cohort','setting','omitted_patient','n_remaining','rho']).to_csv(args.out/'leave_one_patient_out.tsv', sep='\t', index=False, na_rep='NA')
    paths = [args.counts, args.pairs, args.identity_decision, Path(__file__)] + ([args.biokey] if args.biokey else [])
    receipt = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                   scipy=scipy.__version__, seed=SEED, bootstrap_replicates=N_BOOT,
                   permutation_replicates=N_PERM, interval='paired patient percentile 95%',
                   permutation='two-sided absolute rho, 100000 random permutations, +1 correction',
                   sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (args.out/'analysis_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    main()
