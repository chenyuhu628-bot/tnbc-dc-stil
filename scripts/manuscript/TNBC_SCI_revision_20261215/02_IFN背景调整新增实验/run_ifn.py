"""Paired four-component ARTEMIS M5 sensitivity. Run with --preflight before --fit."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT_ROOT = 'outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/'
PATIENTS = INPUT_ROOT + 'pDC_same_trial_new_patients_20261105/patient_inputs.tsv'
SCORES = INPUT_ROOT + 'ARTEMIS_epithelial_IFN_20261105/AddModuleScore_comparison/paired_patient_scores.tsv'
ARCHIVE = 'outputs/ARTEMIS_pDC_within_DC_20261105/contrasts.tsv'
STATES = ['pDC', 'cDC1', 'cDC2', 'mDC']
MODELS = {'A': None, 'B': 'M5_AddModuleScore', 'C': 'M5_expression'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_z(values):
    ranks = pd.Series(values).rank(method='average').to_numpy()
    if not np.std(ranks) > 0:
        raise ValueError('Ranks must vary within the analysis subset')
    return (ranks - ranks.mean()) / ranks.std()


def student_t_critical(probability, df):
    """Integrate the t density with x=sqrt(df)*tan(angle), then invert by bisection."""
    normalizer = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    low, high = 0.0, math.pi / 2
    for _ in range(55):
        angle = (low + high) / 2
        sine, cosine = math.sin(angle), math.cos(angle)
        power = df - 1
        integral = sine if power % 2 else angle
        for order in range(3 if power % 2 else 2, power + 1, 2):
            integral = (sine * cosine ** (order - 1) + (order - 1) * integral) / order
        if .5 + normalizer * integral < probability:
            low = angle
        else:
            high = angle
    return math.sqrt(df) * math.tan((low + high) / 2)


def design(frame, score=None, reference='mDC'):
    # Matches the frozen ARTEMIS four-component design in run_pDC_within_DC.py.
    x = pd.DataFrame({
        'intercept': 1.0,
        'grade3': frame.grade.eq(3),
        'T2': frame['T stage'].eq('T2'),
        'T3_or_T4': frame['T stage'].isin(['T3', 'T4']),
        'fresh': frame.scRNA_material.eq('fresh'),
        'chemistry_v2': frame.chemistry.eq("3' v2"),
        'chemistry_v3_1': frame.chemistry.eq("NextGem 3' v3.1"),
        'immune_lymphoid_logratio': frame.immune_lymphoid_logratio,
    }, index=frame.index, dtype=float)
    x = x.loc[:, x.nunique().gt(1) | x.columns.isin(['intercept'])]
    x['dc_of_mye'] = rank_z(frame.dc_of_mye)
    components = [state for state in STATES if state != reference]
    x[components] = frame[components].div(frame.DC, axis=0) * 10
    if score:
        x['M5'] = rank_z(frame[score])
    return x


def diagnostics(x, detailed=True):
    values = x.to_numpy()
    inverse = np.linalg.pinv(values)
    hat = np.einsum('ij,ji->i', values, inverse)
    rank = np.linalg.matrix_rank(values)
    units = hat >= 1 - 1e-8
    result = dict(n=len(x), columns=x.shape[1], rank=int(rank), residual_df=int(len(x)-rank),
                  max_leverage=float(hat.max()), max_leverage_patient=str(x.index[np.argmax(hat)]),
                  unit_leverage=int(units.sum()), unit_leverage_patients=';'.join(x.index[units]),
                  condition_number=float(np.linalg.cond(values)), terms=';'.join(x.columns))
    if detailed:
        predictors = x.drop(columns='intercept')
        z = (predictors - predictors.mean()) / predictors.std(ddof=0)
        result['condition_number_standardized'] = float(np.linalg.cond(z))
        result['vif'] = dict(zip(z.columns, np.diag(np.linalg.inv(z.corr())))) if rank == x.shape[1] else {}
    return result, inverse, hat


def vector(x, comparator):
    v = pd.Series(0.0, index=x.columns)
    v['pDC'] = 1
    if comparator in x.columns:
        v[comparator] = -1
    return v.to_numpy()


def fit(frame, x, detailed=True):
    check, inverse, hat = diagnostics(x, detailed)
    if check['rank'] < check['columns'] or check['residual_df'] <= 0:
        check['status'] = 'not estimable'
        return check, []
    y = rank_z(frame.TIL)
    beta = inverse @ y
    residual = y - x.to_numpy() @ beta
    covariance = None
    check['status'] = 'point estimate only: unit leverage' if check['unit_leverage'] else 'HC3 available'
    check['R2'] = 1 - float(residual @ residual / (y @ y))
    if not check['unit_leverage']:
        weighted_inverse = inverse * (residual / (1 - hat))
        covariance = weighted_inverse @ weighted_inverse.T
        cooks = residual**2 * hat / (1 - hat)**2 / (check['columns'] * (residual @ residual / check['residual_df']))
        check.update(max_cooks=float(cooks.max()), max_cooks_patient=str(x.index[np.argmax(cooks)]))
    rows = []
    for comparator in STATES[1:]:
        v = vector(x, comparator)
        row = dict(comparator=comparator, beta=float(v @ beta), n=len(x), residual_df=check['residual_df'])
        if covariance is not None and detailed:
            se = float(np.sqrt(v @ covariance @ v))
            single = student_t_critical(.975, check['residual_df']) * se
            family = student_t_critical(1-.05/6, check['residual_df']) * se
            row.update(hc3_se=se, lo95=row['beta']-single, hi95=row['beta']+single,
                       simultaneous_lo95=row['beta']-family, simultaneous_hi95=row['beta']+family)
        rows.append(row)
    return check, rows


def load_inputs(root):
    patients = pd.read_csv(root / PATIENTS, sep='\t').set_index('donor_id')
    scores = pd.read_csv(root / SCORES, sep='\t').set_index('donor_id')
    if not patients.index.is_unique or not scores.index.is_unique:
        raise ValueError('Nonunique donor_id')
    held = patients[patients.group.eq('same_trial_heldout')].copy()
    eligible = held[held.Tumor.ge(20)]
    check_columns = ['TIL', 'Tumor', 'chemistry']
    if len(held) != 41 or len(eligible) != 32 or set(eligible.index) != set(scores.index):
        raise ValueError('Historical patient cohort or score eligibility does not match')
    for name in check_columns:
        if not (eligible[name] == scores.reindex(eligible.index)[name]).all():
            raise ValueError(f'Patient keyed inputs disagree on {name}')
    full = eligible.join(scores[list(filter(None, MODELS.values()))], validate='one_to_one')
    if (full[list(filter(None, MODELS.values()))].isna().any().any() or
            not full[STATES].sum(axis=1).eq(full.DC).all() or not full.Mye.ge(full.DC).all() or
            not full[['Mye', 'lymphoid', 'DC']].ge(20).all().all()):
        raise ValueError('Missing scores or invalid DC count coverage')
    singleton = full.chemistry.eq("3' v2")
    if int(singleton.sum()) != 1:
        raise ValueError('Archived chemistry sensitivity subset changed')
    return held, {32: full, 31: full.loc[~singleton].copy()}


def preflight(root, frames, out):
    checks, support = [], []
    for n, frame in frames.items():
        for model, score in MODELS.items():
            check, _, _ = diagnostics(design(frame, score))
            checks.append(dict(subset=n, model=model, **check))
        for state in STATES:
            frac = frame[state].div(frame.DC)
            support.append(dict(n=n, component=state, detected=int(frac.gt(0).sum()),
                                can_reduce_10pp=int(frac.ge(.1).sum()), can_increase_10pp=int(frac.le(.9).sum()),
                                min_pct=100*float(frac.min()), max_pct=100*float(frac.max())))
    receipt = {
        'patient_key': 'donor_id', 'score_fields_verified': ['TIL', 'Tumor', 'chemistry'],
        'original_n': 41, 'eligibility': 'Tumor >= 20', 'removed_for_n31': 'singleton 3-prime v2',
        'score_rank_correlation': float(frames[32].M5_AddModuleScore.rank().corr(frames[32].M5_expression.rank())),
        'chemistry_counts': {n: frame.chemistry.value_counts().to_dict() for n, frame in frames.items()},
        'input_sha256': {p: digest(root / p) for p in [PATIENTS, SCORES, ARCHIVE]},
        'protocol_sha256': digest(HERE / '拟合前方案.md'), 'diagnostics': checks,
        'versions': dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
    }
    (out / 'preflight.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(support).to_csv(out / 'share_support.tsv', sep='\t', index=False)


def estimate(root, held, frames, out):
    _, check_rows = fit(held, design(held))
    archive = pd.read_csv(root / ARCHIVE, sep='\t').query("cohort == 'same_trial_heldout' and subset == 'DC_ge20'").set_index('comparison')
    for row in check_rows:
        for key in ('beta', 'hc3_se', 'simultaneous_lo95', 'simultaneous_hi95'):
            np.testing.assert_allclose(row[key], archive.loc[row['comparator'], key], rtol=0, atol=1e-9)
    estimates, checks, leave = [], [], []
    for n, frame in frames.items():
        for model, score in MODELS.items():
            check, rows = fit(frame, design(frame, score))
            if rows:
                _, comparison = fit(frame, design(frame, score, reference='cDC2'))
                for result, check_row in zip(rows, comparison):
                    np.testing.assert_allclose(result['beta'], check_row['beta'], rtol=0, atol=1e-9)
                    if 'hc3_se' in result:
                        np.testing.assert_allclose(result['hc3_se'], check_row['hc3_se'], rtol=0, atol=1e-9)
            checks.append(dict(subset=n, model=model, **check))
            estimates.extend(dict(subset=n, model=model, status=check['status'], **row) for row in rows)
            if n == 31:
                for donor in frame.index:
                    reduced = frame.drop(index=donor)
                    loo_check, loo_rows = fit(reduced, design(reduced, score), detailed=False)
                    contrast = next((r['beta'] for r in loo_rows if r['comparator'] == 'cDC2'), None)
                    leave.append(dict(omitted=donor, model=model, beta=contrast, rank=loo_check['rank'],
                                      max_leverage=loo_check['max_leverage'], status=loo_check['status']))
    estimates = pd.DataFrame(estimates)
    changes = estimates.query("comparator == 'cDC2'").pivot(index='subset', columns='model', values='beta')
    for model in ('B', 'C'):
        changes[f'{model}_minus_A'] = changes[model] - changes.A
        changes[f'{model}_relative_pct'] = (changes[model] / changes.A - 1)*100
    omit = pd.DataFrame(leave)
    pair = omit.pivot(index='omitted', columns='model', values='beta')
    pair['B_minus_A'] = pair.B - pair.A
    pair['C_minus_A'] = pair.C - pair.A
    estimates.to_csv(out / 'ifn_estimates.tsv', sep='\t', index=False)
    changes.to_csv(out / 'ifn_changes.tsv', sep='\t')
    omit.to_csv(out / 'ifn_leave_one_diagnostics.tsv', sep='\t', index=False)
    pair.to_csv(out / 'ifn_leave_one_pairs.tsv', sep='\t')
    (out / 'fit_diagnostics.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
    print(estimates.query("comparator == 'cDC2'").to_string(index=False))
    print(changes.to_string())
    print(pair.agg(['min','max']).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    held, frames = load_inputs(args.root)
    if args.fit:
        receipt = json.loads((args.out / 'preflight.json').read_text(encoding='utf-8'))
        assert receipt['protocol_sha256'] == digest(HERE / '拟合前方案.md')
        assert all(digest(args.root / path) == expected for path, expected in receipt['input_sha256'].items())
        estimate(args.root, held, frames, args.out)
    else:
        preflight(args.root, frames, args.out)


if __name__ == '__main__':
    main()
