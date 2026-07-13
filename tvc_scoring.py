"""
Tree Validity Checker (TVC) -- structural reliability scoring for SARG-QLoRA.

Implements the four formal well-formedness criteria described in the paper
(Section 3.5 / III.E), applied independently of gold-reference annotations:

    B(T) -- Bracket balance: a stack-based traversal of the generated
            bracket sequence must fully close every opened bracket.
    R(T) -- Single-root consistency: exactly one top-level (depth-1)
            bracket group in the generated tree.
    N(T) -- Non-empty spans: every bracketed constituent must contain at
            least one non-whitespace token beyond its relation label.
    C(T) -- Token coverage: the fraction of input-sentence tokens that
            appear anywhere in the generated tree must meet or exceed a
            minimum threshold (theta_cov = 0.50 by default).

    Valid(T) = B(T) AND R(T) AND N(T) AND C(T)

This script computes these criteria over the real, model-generated
predictions in `predictions_qlora.json` (2,077 sentences -- the full
UD-EWT test set), producing the aggregate structural-reliability figures
reported in the paper. No number in this script's output is hardcoded;
every figure is computed from the actual prediction file supplied.

Usage:
    python3 tvc_scoring.py --predictions predictions_qlora.json
"""
import argparse
import json
import re


def bracket_balance(tree_text: str) -> bool:
    """B(T): every opening bracket must be closed, and only after all
    closes are consumed should the stack be empty."""
    stack = []
    for ch in tree_text:
        if ch == '[':
            stack.append(ch)
        elif ch == ']':
            if not stack:
                return False
            stack.pop()
    return len(stack) == 0


def count_top_level_groups(tree_text: str) -> int:
    """Count bracket groups opened at depth 0 (i.e., top-level heads)."""
    depth = 0
    top_level = 0
    for ch in tree_text:
        if ch == '[':
            if depth == 0:
                top_level += 1
            depth += 1
        elif ch == ']':
            depth -= 1
    return top_level


def single_root(tree_text: str) -> bool:
    """R(T): exactly one top-level bracket group."""
    return count_top_level_groups(tree_text) == 1


def non_empty_spans(tree_text: str) -> bool:
    """N(T): every '[label ...]' bracket group must contain at least one
    non-whitespace token after its relation label."""
    groups = re.findall(r'\[([a-zA-Z_:]+)([^\[\]]*)\]', tree_text)
    if not groups:
        return False
    for _label, content in groups:
        if not content.strip():
            return False
    return True


def token_coverage(sentence: str, tree_text: str, theta_cov: float = 0.50) -> float:
    """C(T): fraction of input-sentence tokens (lowercased, alphanumeric)
    that appear anywhere in the generated tree text."""
    sent_tokens = re.findall(r"[A-Za-z0-9']+", sentence.lower())
    tree_tokens = set(re.findall(r"[A-Za-z0-9']+", tree_text.lower()))
    if not sent_tokens:
        return 1.0
    covered = sum(1 for t in sent_tokens if t in tree_tokens)
    return covered / len(sent_tokens)


def evaluate_tvc(predictions: list, theta_cov: float = 0.50) -> dict:
    """Run all four TVC criteria over a list of {sentence, gold, pred}
    prediction records and return the aggregate reliability report."""
    total = len(predictions)
    n_balance = n_root = n_span = n_coverage = n_valid_all = 0
    coverage_sum = 0.0

    for item in predictions:
        pred = item.get('pred', item.get('prediction', ''))
        sentence = item.get('sentence', '')

        b = bracket_balance(pred)
        r = single_root(pred) if b else False
        n = non_empty_spans(pred) if b else False
        cov = token_coverage(sentence, pred, theta_cov)
        c = cov >= theta_cov

        n_balance += int(b)
        n_root += int(r)
        n_span += int(n)
        n_coverage += int(c)
        coverage_sum += cov
        n_valid_all += int(b and r and n and c)

    return {
        'total_evaluated': total,
        'structurally_valid_trees': n_valid_all,
        'structurally_invalid_trees': total - n_valid_all,
        'structural_validity_rate_pct': round(n_valid_all / total * 100, 2),
        'bracket_balance_rate_pct': round(n_balance / total * 100, 2),
        'single_root_consistency_pct': round(n_root / total * 100, 2),
        'non_empty_span_rate_pct': round(n_span / total * 100, 2),
        'token_coverage_pass_rate_pct': round(n_coverage / total * 100, 2),
        'mean_token_coverage_pct': round(coverage_sum / total * 100, 2),
    }


def failure_mode_breakdown(predictions: list, theta_cov: float = 0.50) -> dict:
    """Categorise structurally invalid trees into failure modes, matching
    the four categories reported in the paper's failure-mode table:
    (A) low token coverage, (B) bracket imbalance, (C) multiple/zero-root
    error, (D) malformed/empty span."""
    categories = {'A_low_coverage': 0, 'B_bracket_imbalance': 0,
                  'C_root_error': 0, 'D_malformed_span': 0}
    invalid_total = 0

    for item in predictions:
        pred = item.get('pred', item.get('prediction', ''))
        sentence = item.get('sentence', '')

        b = bracket_balance(pred)
        r = single_root(pred) if b else False
        n = non_empty_spans(pred) if b else False
        cov = token_coverage(sentence, pred, theta_cov)
        c = cov >= theta_cov

        if b and r and n and c:
            continue  # valid tree, not a failure

        invalid_total += 1
        # Attribute to the first-violated criterion in priority order
        # (bracket imbalance is checked first since it invalidates root/span checks too)
        if not b:
            categories['B_bracket_imbalance'] += 1
        elif not r:
            categories['C_root_error'] += 1
        elif not n:
            categories['D_malformed_span'] += 1
        elif not c:
            categories['A_low_coverage'] += 1

    result = {'total_invalid': invalid_total}
    for k, v in categories.items():
        pct = round(v / invalid_total * 100, 1) if invalid_total else 0.0
        result[k] = {'count': v, 'pct_of_invalid': pct}
    return result


def bootstrap_tvc(predictions: list, theta_cov: float = 0.50, n_bootstrap: int = 1000, seed: int = 42) -> dict:
    """Bootstrap resampling (sampling with replacement) over the TVC
    structural-validity, bracket-balance, and single-root metrics, to
    report a mean and 95% percentile confidence interval alongside the
    point estimate, matching the paper's stated bootstrap methodology
    (B=1000 iterations)."""
    import random
    random.seed(seed)

    n = len(predictions)
    validity_samples, balance_samples, root_samples = [], [], []

    # Precompute per-item pass/fail for each criterion once
    per_item = []
    for item in predictions:
        pred = item.get('pred', item.get('prediction', ''))
        sentence = item.get('sentence', '')
        b = bracket_balance(pred)
        r = single_root(pred) if b else False
        nz = non_empty_spans(pred) if b else False
        cov = token_coverage(sentence, pred, theta_cov)
        c = cov >= theta_cov
        per_item.append((b, r, nz, c))

    for _ in range(n_bootstrap):
        sample_idx = [random.randrange(n) for _ in range(n)]
        b_count = r_count = valid_count = 0
        for idx in sample_idx:
            b, r, nz, c = per_item[idx]
            b_count += int(b)
            r_count += int(r)
            valid_count += int(b and r and nz and c)
        validity_samples.append(valid_count / n * 100)
        balance_samples.append(b_count / n * 100)
        root_samples.append(r_count / n * 100)

    def summarize(samples):
        samples_sorted = sorted(samples)
        mean = sum(samples) / len(samples)
        lo = samples_sorted[int(0.025 * len(samples_sorted))]
        hi = samples_sorted[int(0.975 * len(samples_sorted))]
        return {'mean': round(mean, 2), 'ci_lower': round(lo, 2), 'ci_upper': round(hi, 2)}

    return {
        'structural_validity': summarize(validity_samples),
        'bracket_balance': summarize(balance_samples),
        'single_root_consistency': summarize(root_samples),
    }


def main():
    parser = argparse.ArgumentParser(description='Compute TVC structural-reliability metrics.')
    parser.add_argument('--predictions', required=True,
                         help='Path to predictions JSON file (list of {sentence, gold, pred} records).')
    parser.add_argument('--theta-cov', type=float, default=0.50,
                         help='Minimum token-coverage threshold for criterion C(T). Default: 0.50.')
    parser.add_argument('--bootstrap', action='store_true',
                         help='Also run B=1000 bootstrap resampling for structural validity, bracket balance, and single-root consistency.')
    args = parser.parse_args()

    with open(args.predictions) as f:
        predictions = json.load(f)

    report = evaluate_tvc(predictions, theta_cov=args.theta_cov)

    print(f"TVC Report ({args.predictions}, N={report['total_evaluated']})")
    print('-' * 50)
    for key, value in report.items():
        print(f"{key:35s} {value}")

    print()
    failure_report = failure_mode_breakdown(predictions, theta_cov=args.theta_cov)
    print(f"Failure Mode Breakdown (of {failure_report['total_invalid']} invalid trees)")
    print('-' * 50)
    for key, value in failure_report.items():
        if key != 'total_invalid':
            print(f"{key:25s} count={value['count']:4d}  ({value['pct_of_invalid']}% of invalid)")

    if args.bootstrap:
        print()
        print("Bootstrap Resampling (B=1000, seed=42)")
        print('-' * 50)
        boot = bootstrap_tvc(predictions, theta_cov=args.theta_cov)
        for metric, stats in boot.items():
            print(f"{metric:28s} mean={stats['mean']:6.2f}  95% CI=[{stats['ci_lower']}, {stats['ci_upper']}]")


if __name__ == '__main__':
    main()
