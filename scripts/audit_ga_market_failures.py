"""Read-only training audit, or a completed explicit-calendar market-pilot audit."""
from pathlib import Path
from collections import Counter
import argparse
import json
import math
import hashlib
import re
import shlex
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Genetic_Algorithm.artifacts import read_verified_manifest, write_artifact
from Genetic_Algorithm.discovery_audit import (
    audit_search, diagnostic_funnel, finite, record_flags, training_arm_audit,
    training_evidence_funnel, training_identity_summary,
)


def _check_training_evidence(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'research_stage_plan':
                continue  # Future stage dates are metadata, not observations.
            if key in {'end', 'period_end'} and isinstance(item, str) and re.match(r'\d{4}-\d{2}-\d{2}', item):
                if item[:10] > '2025-06-30':
                    raise ValueError('observed evidence extends beyond training')
            _check_training_evidence(item)
    elif isinstance(value, list):
        for item in value:
            _check_training_evidence(item)


def audit_training(root, output):
    """Only read the two plans and their declared training observed manifests."""
    root, output = Path(root).resolve(), Path(output).resolve()
    protected = [root, root.with_name(root.name + '.runtime'), root.with_name(root.name + '.inputs')]
    if any(output.is_relative_to(path) for path in protected):
        raise ValueError('audit output must be outside historical run/runtime/inputs')
    if output.exists():
        raise FileExistsError(output)
    commitments, byte_hashes = {}, {}

    def read(relative):
        path = root / relative
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError('training input path escapes declared run')
        document = read_verified_manifest(path)
        commitments[str(path)] = document['sha256']
        byte_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return document

    top, plan = read('experiment.json'), read('market/experiment.json')
    if (top.get('kind') != 'parent_budget_market_pilot_v1' or
            plan.get('kind') != 'explicit_calendar_independent_evidence_v1' or
            top.get('uses_2026') is not False or plan.get('uses_2026') is not False):
        raise ValueError('requires the historical explicit-calendar parent-budget design')
    for parent, child in [('runtime_sha256', 'runtime_snapshot_sha256'),
                          ('inputs_sha256', 'input_snapshot_sha256')]:
        if not top.get(parent) or top[parent] != plan.get(child):
            raise ValueError('runtime/input commitment mismatch')
    folds = plan['folds']
    if len(folds) != 1 or folds[0]['train']['end'][:10] != '2025-06-30':
        raise ValueError('training audit only supports the frozen 2025Q2 boundary')
    if len(plan['arms']) != top['market_searches']:
        raise ValueError('declared training arms do not reconcile')
    reference_ids = {r['identifier'] for r in plan['reference_library']['factors']}
    config_differences = {}
    for arm, config in plan['arms'].items():
        if arm.startswith('genetic_parent_strict_s'):
            legacy_arm = arm.replace('genetic_parent_strict_s', 'genetic_parent_legacy_s', 1)
            legacy = plan['arms'][legacy_arm]
            diff = {k: {'legacy': legacy.get(k), 'strict': config.get(k)}
                    for k in set(legacy) | set(config) if legacy.get(k) != config.get(k)}
            if set(diff) != {'route_aware_parent_budget'}:
                raise ValueError('parent-budget comparison changed additional variables')
            config_differences[arm] = diff
    rows = []
    for arm, config in plan['arms'].items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', arm):
            raise ValueError('unsafe arm name')
        observed = read(f'market/controls_01/observed_{arm}.json')
        for record in observed['fitness'].values():
            _check_training_evidence(record)
            cells = record.get('temporal_state', {}).get('cells', {})
            if any(re.search(r'202[6-9]|2025Q[34]', cell) for cell in cells):
                raise ValueError('observed state evidence extends beyond training')
        row = training_arm_audit(observed, config, reference_ids)
        row.update(arm=arm, source_observed_sha256=observed['sha256'])
        rows.append(row)
    if len({row['training_fingerprint'] for row in rows}) != 1:
        raise ValueError('cannot pool identities across different training contexts')
    groups = {}
    for method in sorted({row['arm'].rsplit('_s', 1)[0] for row in rows}):
        members = [row for row in rows if row['arm'].rsplit('_s', 1)[0] == method]
        new = [r for row in members for r in row['records'] if not r['is_fixed_baseline']]
        groups[method] = {
            'runs': len(members), 'search_calls': sum(r['budget']['used'] for r in members),
            'preparation_calls': sum(r['budget']['preparation_used'] or 0 for r in members),
            'physical_calls': sum(r['budget']['actual_calls'] for r in members),
            'calls_by_category': dict(sum((Counter(r['budget']['calls_by_category']) for r in members), Counter())),
            'record_funnel': training_evidence_funnel(new),
            'identities': training_identity_summary([(r['expression_id'], r) for r in new]),
            'new_certified_observations': sum(r['selections']['certified']['new_count'] for r in members),
            'new_pending_observations': sum(r['selections']['pending']['new_count'] for r in members),
            'new_pending_ids': sorted({i for r in members for i in r['selections']['pending']['new_ids']}),
            'parent_classes': dict(sum((Counter(r['parents']['all_proposal_parent_classes']) for r in members), Counter())),
            'pair_record_funnel': training_evidence_funnel([r for r in new if r['discovery_source'] == 'independent_pair']),
        }
    # This is a fresh read of the same allowlist, never a run-directory scan.
    for path, digest in byte_hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('training source changed during audit')
    result = {
        'kind': 'parent_budget_training_efficiency_audit_v1', 'source_run': str(root),
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        'command': ['./.venv/bin/python', 'scripts/audit_ga_market_failures.py', '--mode', 'training',
                    '--run-dir', str(root), '--output', str(output)],
        'artifacts': commitments, 'input_bytes_sha256': byte_hashes,
        'audit_code_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in (Path(__file__).resolve(), Path(__file__).resolve().parents[1] /
                                          'Genetic_Algorithm/discovery_audit.py')},
        'source_unchanged_during_audit': True, 'training_only': True, 'uses_2026': False,
        'validation_outcomes_loaded': False, 'raw_market_data_loaded': False,
        'new_backtest_calls': 0, 'search_engine_modified': False,
        'rows': rows, 'groups': groups,
        'strict_legacy_configuration_differences': config_differences,
        'physical_training_call_total': sum(r['budget']['actual_calls'] for r in rows),
        'accounting_scope': 'physical calls include shared preparation once; no virtual per-arm preparation charge or validation calls added',
        'field_sources': {
            'budget': 'research.backtest_budget; calls_by_category includes preparation already',
            'fixed_baseline': 'research.baseline_search.records',
            'pair': 'research.pair_discovery.calls_by_expression (nested base-call subbudget)',
            'parent': 'generations[].variation_lineage and decision-time parent_budget_evidence',
            'random': 'research.search_strategy.proposal_expression_ids',
            'funnel_and_identities': 'fitness.<expression_id>; final saved training evidence, not decision-time history',
            'selection': 'candidates and pending_candidates; pending is not certification',
        },
        'limitations': [
            'UNAVAILABLE is missing evidence, not a failed performance test or zero.',
            'Initial/mechanism/other immigrant first-proposal provenance is unavailable when no explicit identity log exists.',
            'Legacy parents have no saved decision-time budget evidence; final evidence is not substituted.',
            'No per-candidate category timeline, wall time, memory, or full cache identity history is reconstructed.',
            'Exact membership/behavior identities are not a pairwise low-correlation certificate.',
            'Formula/record/parent contribution counts are not physical calls or independent factors.',
            'No historical validation or 2026 returns are read, no market evaluation is rerun.',
        ],
    }
    return write_artifact(output, result, immutable=True)


def write_training_review(audit_path, report_path):
    """Render only the newly written training audit, with no source-data reads."""
    audit_path, report_path = Path(audit_path).resolve(), Path(report_path).resolve()
    if report_path.parent != audit_path.parent:
        raise ValueError('training review must share the new audit output directory')
    audit = read_verified_manifest(audit_path)
    lines = [
        '# A1：父代预算对照的训练效率与失败路径审计', '',
        f"数据来源：`{audit['source_run']}`。审计指纹：`{audit['sha256']}`。", '',
        f"生成时间：{audit['created_at']}。", '',
        '本报告只使用两份实验计划和计划声明的训练 observed 文件。没有读取筛选/最终结果、原始行情或 2026 收益，没有重新运行回测。所有漏斗均为最终保存的训练证据交集，不是实际执行顺序。', '',
        '## 1. 逐任务预算与候选', '',
        '| arm | 搜索调用 | 准备调用 | 实际调用 | 新记录 | 正质量记录 | 新训练认证 | 新待验证 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in audit['rows']:
        b, f, s = row['budget'], row['new_funnel']['ordered_counts'], row['selections']
        lines.append(f"| {row['arm']} | {b['used']} | {b['preparation_used']} | {b['actual_calls']} | {row['new_records']} | {f['positive_absolute_quality']} | {s['certified']['new_count']} | {s['pending']['new_count']} |")
    lines += ['', f"物理训练调用合计：**{audit['physical_training_call_total']}**。预算与分类均已对账。准备在执行它的任务中计费一次；主动任务使用共享缓存，不能把候选归因累计值、准备分类或研究周期子预算再加到实际调用上。", '',
              '## 2. 方法汇总与精确身份去重', '',
              '| 方法 | 搜索调用 | 正质量记录 | 公式+方向数/缺方向 | 持仓符号身份数/缺身份 | 行为账本身份数/缺身份 | 新待验证结构数 |',
              '| --- | ---: | ---: | --- | --- | --- | ---: |']
    for method, group in audit['groups'].items():
        ids, f = group['identities'], group['record_funnel']['ordered_counts']
        cells = [f"{ids[k]['unique']}/{ids[k]['missing']}" for k in ('formula_direction', 'position_membership', 'behavior_account')]
        lines.append(f"| {method} | {group['search_calls']} | {f['positive_absolute_quality']} | {' | '.join(cells)} | {len(group['new_pending_ids'])} |")
    lines += ['', '这些身份统计是同一训练上下文下的精确去重。持仓身份只编码符号，行为身份还包含排名、权重、profile 与收益。不同身份不等于低相关；没有完整保存的候选间相似度证据时，不能据此给出独立因子数量。缺失身份单列，未用零替代。', '',
              '## 3. 预算去向', '',
              '| 方法 | 调用分类与数量（含准备，嵌套归因不另加） |', '| --- | --- |']
    for method, group in audit['groups'].items():
        lines.append(f"| {method} | " + '；'.join(f'{k}={v}' for k, v in group['calls_by_category'].items()) + ' |')
    lines += ['', '候选 `training_backtest_calls` 是归因字段，可能包含复用准备记录的历史费用，不作为实际调用真源。逐任务的归因和与物理调用差额保存在 audit.json。参数邻域和状态检查已经在分类调用中，研究周期和配对子预算是其中的子集。', '',
              '## 4. 正质量候选的后续证据', '',
              '| 方法 | 基础质量门后 | 再过完整库差异 | 再过资格/增量 | 再无已确认状态亏损 | 再过绝对参数平台 | 再过完整时间/状态证据 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method, group in audit['groups'].items():
        f = group['record_funnel']['ordered_counts']
        keys = ['absolute_quality_gate', 'low_library_similarity', 'route_increment_satisfied',
                'no_confirmed_state_loss', 'absolute_parameter_pass', 'complete_time_state_profit_certificate']
        lines.append(f"| {method} | " + ' | '.join(str(f[k]) for k in keys) + ' |')
    for method, group in audit['groups'].items():
        f = group['record_funnel']
        lines += ['', f'### {method}', '', '正质量记录的状态分布：', '']
        lines += [f'- `{key}`：`{json.dumps(value, ensure_ascii=False, sort_keys=True)}`。'
                  for key, value in f['positive_statuses'].items()]
        lines += ['', '保存的失败/未满足原因（同一记录可以出现多次不同原因，不可相加为候选数）：', '']
        lines += [f'- {key}：{value}。' for key, value in sorted(f['positive_reason_counts'].items(), key=lambda x: (-x[1], x[0]))]
    lines += ['', '## 5. 父代与配对探索', '',
              '| arm | 全提案父代贡献 | 首次评估子代/有效子代 | 决策时证据 | 修复超额代数 | 配对记录/正质量记录 |',
              '| --- | --- | --- | --- | ---: | --- |']
    for row in audit['rows']:
        p, pair = row['parents'], row['discovery_sources']['independent_pair']['ordered_counts']
        lines.append(f"| {row['arm']} | `{json.dumps(p['all_proposal_parent_classes'], sort_keys=True)}` | {p['first_evaluated_children']}/{p['effective_first_children']} | `{json.dumps(p['decision_time_evidence'], sort_keys=True)}` | {len(p['repair_quota_violations'])} | {pair['diagnosed_records']}/{pair['positive_absolute_quality']} |")
    lines += ['', '父代贡献是提案单位，缓存或持仓别名可能消耗零次回测。旧 GA 缺少决策时资格快照，不能用终态证据追认其当时违规；新 GA 的快照、修复理由及每代配额均在 audit.json 中可追溯。机会保护仅有代末档案快照，不能重建完整决策史。', '',
              '## 6. 归因结论与下一项开发', '']
    genetic = [r for r in audit['rows'] if r['search_strategy'] == 'genetic']
    genetic_calls = sum(r['budget']['used'] for r in genetic)
    pair_calls = sum(r['budget']['calls_by_category'].get('pair_discovery', 0) for r in genetic)
    pair_records = [r for row in genetic for r in row['records'] if r['discovery_source'] == 'independent_pair']
    pair_positive = sum(r['flags']['positive_absolute_quality'] for r in pair_records)
    pair_finite = sum(r['absolute_quality'] is not None for r in pair_records)
    pair_reasons = Counter(reason for r in pair_records for reason in r['saved_reasons'] or [])
    lines += [
        f"**主要瓶颈：本轮有界配对模板的训练基础质量产出不足。** {len(genetic)} 个 GA 任务的配对基础账本消耗 {pair_calls} 次调用，占 GA 搜索调用 {genetic_calls} 次的 {100 * pair_calls / genetic_calls if genetic_calls else 0:.2f}%；{len(pair_records)} 条配对记录中正绝对质量为 {pair_positive} 条，跨任务共 {len({r['expression_id'] for r in pair_records})} 个表达式身份。范围限定为本次模板、数据、3 日成本口径和预算，不否定所有交互或经济机制。", '',
        f"配对记录中 {pair_finite} 条保存了有限绝对质量，其他记录未到达可用质量结果。保存原因包括：`{json.dumps(dict(pair_reasons), ensure_ascii=False, sort_keys=True)}`。因此不能把全部损失解释为终端稀疏、数据错误或统计检验过严；成本后表现不佳与部分计算/统计量不可用同时存在。", '',
        '**父代规则的执行效果与收益效果分开。** 新旧 GA 的冻结配置仅差父代预算资格开关；实际资源分布变化可追溯，但本次没有做随机化因果推断，也没有读取验证收益。正质量数量下降不单独代表规则变差，持仓/账本身份增多也不单独代表有效因子增多。', '',
        '**竞争解释：** 更少主池父代可能降低局部有效探索机会；稀疏状态支持也可能阻止少数基础质量合格结构形成完整证据。相同 seed 不保证不同规则走相同候选轨迹。历史记录没有完整单候选阶段费用与耗时，不能证明重复邻域/状态计算是主要浪费，也不能估算删除检查后的收益。', '',
        '**A2 的具体建议：先补齐逐次真实调用遥测，不先修改选择、缓存或晋升门槛。** 在现有预算入口与类别作用域补充 arm/seed、阶段、候选或参考身份、调用类别、调用序号、耗时，以及缓存命中/失效身份；记录失败与未完成检查，嵌套作用域仍只记一笔物理调用。该遥测是后续开发建议，本次没有修改回测引擎。', '',
        '**停止/继续条件：** 遥测开关关闭须保持旧行为；固定候选序列下开启后因子、双账本、资格与物理调用数一致；有实际重复计算证据才选一个缓存/调度优化，没有证据则 A2 以“不改调度”结束。随后 B1 优先研究新的有限机制定义和匹配简单对照，旧配对模板保留为研究对照，不仅靠增加 seed 或预算继续同一搜索。新终端若未达到事前训练标准，则停止对应分支，不降低准入。', '',
        '**本轮未证明：** GA 比随机搜索更有效、已发现稳健独立因子、移除配对即可节省同等调用或改善收益。待验证候选仍不是训练认证；同一结构被多个方法命中只计同一结构。', '',
        '## 7. 尚不可判断的范围', '',
    ]
    lines += [f'- {item}' for item in audit['limitations']]
    lines += ['', '本次没有修改特征或选币计算链路，未引入新的未来函数；未重算因子，因此本次不宣称执行了动态 cutoff 验证。', '',
              '## 8. 复现入口', '',
              '下面是本次审计命令。输出不可覆盖，复现时将输出目录改成新的独立目录；加 `--report` 可同时生成 Markdown 报告。', '',
              '```bash', shlex.join(audit['command']), '```', '']
    with report_path.open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))
    return report_path


def audit(root, output):
    root = Path(root).resolve();market = root/'market';folder = market/'controls_01'
    hashes = {}
    def read(path):
        result = read_verified_manifest(path);hashes[str(path)] = result['sha256'];return result
    top = read(root/'summary.json');plan = read(root/'experiment.json')
    summary = read(market/'summary.json');market_plan = read(market/'experiment.json')
    if top['status'] != 'complete' or summary['status'] != 'complete' or top.get('uses_2026') is not False:
        raise ValueError('requires a complete historical market pilot')
    if top['experiment_sha256'] != plan['sha256'] or summary['plan_sha256'] != market_plan['sha256']:
        raise ValueError('experiment commitment mismatch')
    if len(market_plan['folds']) != 1 or summary['outer_evaluation_performed']:
        raise ValueError('this audit targets one explicit-calendar joint test')
    bank = read(folder/'candidate_bank.json');screen = read(folder/'screening.json');gate = read(folder/'independent_gate.json')
    commitment = read(market/'gates_commitment.json')
    for group in ['banks', 'screenings', 'gates']:
        for path, digest in commitment[group].items():
            if read(Path(path))['sha256'] != digest: raise ValueError('gate commitment mismatch')
    if gate['bank_sha256'] != bank['sha256'] or screen['bank_sha256'] != bank['sha256'] or gate['screening_sha256'] != screen['sha256']:
        raise ValueError('screening/test do not refer to the same frozen bank')
    rows, all_records, pairs, by_method = [], {}, {}, {}
    for arm in market_plan['arms']:
        observed = read(folder/f'observed_{arm}.json');research = observed['research']
        fixed = {r['expression_id'] for r in research['baseline_search']['records']}
        new = {i: r for i,r in observed['fitness'].items() if i not in fixed}
        tests, screening = {}, {}
        for key, entry in bank['entries'].items():
            if arm in entry['arms']:
                i = entry['candidate']['expression_id']
                tests[i] = {'pipeline_passed': gate['records'][key]['status'] == 'accepted',
                    'diagnostic_passed': gate['records'][key]['independent_evidence']['passed']}
                screening[i] = screen['records'][key]
        shared = audit_search(observed, {'search': {'records': tests}}, screening)
        first_lineage = [r for g in observed['generations'] for r in g.get('variation_lineage', []) if r.get('first_evaluation')]
        parent_flags = Counter()
        for child in first_lineage:
            for index, parent in enumerate(child['parents']):
                pool = child.get('parent_pool_classes', [])
                parent_class = pool[index] if index < len(pool) else 'unknown'
                parent_flags[parent_class + '_contributions'] += 1
                record = observed['fitness'].get(parent, {})
                f = record_flags(record);parent_flags['observed_parent_contributions'] += 1
                if record.get('reference_comparison', {}).get('comparisons') and not f['low_library_similarity']:
                    parent_flags['known_library_duplicate'] += 1
                    parent_flags[parent_class + '_known_library_duplicate'] += 1
                if record.get('qualification', {}).get('route') == 'replacement' and not record.get('baseline_incremental', {}).get('passed'):
                    parent_flags['replacement_without_positive_paired_bound'] += 1
                    parent_flags[parent_class + '_replacement_without_positive_paired_bound'] += 1
        pair_ids = set(research.get('pair_discovery', {}).get('calls_by_expression', {}))
        pair_records = {i: observed['fitness'][i] for i in pair_ids if i in observed['fitness']}
        method = 'fixed' if arm == 'fixed_baselines' else arm.rsplit('_s', 1)[0]
        for i, record in new.items():
            identity = (i, record.get('direction'))
            all_records.setdefault(identity, []).append(record)
            by_method.setdefault(method, {}).setdefault(identity, []).append(record)
        for i, record in pair_records.items():pairs.setdefault((i, record.get('direction')), []).append(record)
        rows.append({'arm': arm, 'method': 'fixed' if arm == 'fixed_baselines' else arm.rsplit('_s', 1)[0],
            'evaluations_including_fixed_bank': observed['evaluations'], 'new': diagnostic_funnel(new),
            'fixed': diagnostic_funnel({i:r for i,r in observed['fitness'].items() if i in fixed}),
            'pair': diagnostic_funnel(pair_records),
            'pair_raw_quality': {'finite_quality_records':sum(finite(r.get('absolute_quality')) for r in pair_records.values()),
                'positive_without_validity_filter':sum(finite(r.get('absolute_quality')) and r['absolute_quality']>0 for r in pair_records.values()),
                'maximum_absolute_quality':max((r['absolute_quality'] for r in pair_records.values() if finite(r.get('absolute_quality'))), default=None),
                'validity':dict(Counter(str(r.get('exploration_validity_passed','missing')) for r in pair_records.values()))},
            'cost_and_provenance': shared,
            'parent_contributions_at_first_child_evaluation': dict(parent_flags),
            'training_certified': len(observed['candidates']), 'training_pending': len(observed['pending_candidates']),
            'research_cycle': {k:v for k,v in research.get('research_cycle_budget', {}).items() if k in {'actual_calls','productive_records','progress_records','complete_feedback','incomplete_cohorts'}}})
    groups = {}
    for method in sorted({r['method'] for r in rows}):
        members = [r for r in rows if r['method'] == method]
        counts = {k:sum(r['new']['ordered_counts'][k] for r in members) for k in members[0]['new']['ordered_counts']}
        groups[method] = {'runs': len(members), 'new_record_funnel': counts,
            'unique_formula_direction_keys':len(by_method.get(method,{})),
            'unique_ever_positive_quality':sum(any(record_flags(r)['positive_absolute_quality'] for r in observed) for observed in by_method.get(method,{}).values()),
            'positive_routes': dict(sum((Counter(r['new']['positive_routes']) for r in members), Counter())),
            'positive_parameter_status': dict(sum((Counter(r['new']['positive_parameter_status']) for r in members), Counter())),
            'positive_saved_reason_counts': dict(sum((Counter(r['new']['positive_saved_reason_counts']) for r in members), Counter())),
            'parent_contributions': dict(sum((Counter(r['parent_contributions_at_first_child_evaluation']) for r in members), Counter())),
            'pair_records': sum(r['pair']['ordered_counts']['diagnosed_records'] for r in members),
            'pair_positive_quality_records': sum(r['pair']['ordered_counts']['positive_absolute_quality'] for r in members),
            'search_calls': sum(r['cost_and_provenance']['search_calls'] for r in members),
            'training_calls': sum(r['cost_and_provenance']['actual_training_calls'] for r in members),
            'productive_feedback_records': sum(r['cost_and_provenance']['productive_feedback_records'] for r in members)}
    candidates = []
    for key,entry in bank['entries'].items():
        i = entry['candidate']['expression_id']
        representative = next((read(folder/f'observed_{arm}.json')['fitness'][i]
                               for arm in entry['arms'] if i in read(folder/f'observed_{arm}.json')['fitness']), None)
        if representative is None:raise ValueError('frozen representative diagnostic missing')
        final = gate['records'][key];q3 = screen['records'][key]
        e = final['independent_evidence'];hypotheses = e['hypotheses']
        candidates.append({'expression_id': i, 'ast': entry['candidate']['ast'], 'direction': entry['candidate']['direction'],
            'kind': entry['kind'], 'qualification_route': entry.get('qualification', {}).get('route'),
            'source_arms': entry['arms'], 'training_certification': entry['training_certification'],
            'training_accounts': representative.get('three_day_accounts'),
            'training_parameter': {k:v for k,v in representative.get('training_parameter_stability',{}).items() if k in {
                'applicable','absolute_stability_status','absolute_positive_fraction','neighbor_absolute_objective_q25','neighbor_state_stability_status','neighbor_time_lower_bound_q25'}},
            'training_state': {k:v for k,v in representative.get('temporal_state',{}).items() if k in {
                'risk_status','admission_status','full_state_coverage','robust_sharpe_lower_bound','confirmed_loss_cells'}},
            'q3': {'status':q3['status'],'reasons':q3['reasons'],'funded':q3.get('metrics'),'trading_net':q3.get('trading_net')},
            'q4': {'status':final['status'],'reasons':final['reasons'],'funded':final.get('metrics'),
                   'trading_net':final.get('trading_net'),'hypotheses':hypotheses}})
    def unique_summary(data):
        return {'formula_direction_keys':len(data),
            'ever_positive_quality':sum(any(record_flags(x)['positive_absolute_quality'] for x in observations) for observations in data.values()),
            'all_observations_positive_quality':sum(all(record_flags(x)['positive_absolute_quality'] for x in observations) for observations in data.values()),
            'interpretation':'dependent formulas/holdings; ever measured is a diagnostic union, not a selected live candidate bank'}
    result = {'kind':'frozen_market_failure_audit_v1','source_run':str(root),'artifacts':hashes,
        'rows':rows,'groups':groups,'pooled_new_structures':unique_summary(all_records),'pooled_pair_structures':unique_summary(pairs),
        'top_training_quality_examples':[{'expression_id':i,'direction':direction,
                'absolute_quality':observations[0].get('absolute_quality'),
                'parameter':{k:v for k,v in observations[0].get('training_parameter_stability',{}).items() if k in {'absolute_stability_status','absolute_positive_fraction','neighbor_absolute_objective_q25','neighbor_state_stability_status','variant_count','check_source'}},
                'state':{k:v for k,v in observations[0].get('temporal_state',{}).items() if k in {'admission_status','risk_status','confirmed_loss_cells'}},
                'qualification_route':observations[0].get('qualification',{}).get('route'),
                'selection':'training absolute quality only; first stored observation; no validation-outcome sorting'}
                for (i,direction),observations in sorted(all_records.items(),key=lambda item: -(item[1][0].get('absolute_quality') if finite(item[1][0].get('absolute_quality')) else -math.inf))[:5]],
        'parent_count_unit':'first attributed child evaluation attempts; aliases may cost zero; not a ledger-call share',
        'candidates':candidates,'joint_test':{k:v for k,v in gate['joint_test'].items() if k != 'records'},
        'training_call_total':sum(r['cost_and_provenance']['actual_training_calls'] for r in rows),
        'q3_accepted':sum(c['q3']['status']=='accepted' for c in candidates),
        'q4_accepted':sum(c['q4']['status']=='accepted' for c in candidates),
        'unseen_claim_permitted':False,'uses_2026':False,'search_engine_modified':False,
        'scope':'read-only diagnosis; positive quality is not admission; unchecked is not failed; run-record sums are not independent factors'}
    assert result['training_call_total'] == top['comparison']['total_training_backtest_calls']
    return write_artifact(output, result, immutable=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--mode', choices=('market', 'training'), default='market',
                        help='training reads declared observed manifests only; market retains the completed-pilot audit')
    parser.add_argument('--report', help='training-only Markdown report in the audit output directory')
    args=parser.parse_args()
    if args.mode == 'market' and args.report:
        parser.error('--report is only supported in training mode')
    if args.mode == 'training' and args.report:
        target, report = Path(args.output).resolve(), Path(args.report).resolve()
        if report.parent != target.parent or report.exists():
            parser.error('--report must be a new file alongside --output')
    result = audit_training(args.run_dir,args.output) if args.mode == 'training' else audit(args.run_dir,args.output)
    if args.report:
        write_training_review(result, args.report)
    print(result,flush=True)
