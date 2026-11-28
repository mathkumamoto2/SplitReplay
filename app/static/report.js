'use strict';

// Explicit projection: new API fields must not silently enter aggregate exports.
function buildAuditExport(report, dataset, scope, exportedAt) {
  if (scope !== 'full' && scope !== 'aggregate') throw new Error('Unknown report scope.');
  const envelope = {
    product: 'SplitReplay', report_version: 1, scope, exported_at: exportedAt,
    sharing_note: scope === 'full'
      ? 'Contains dataset identifiers and evidence samples. Review before sharing.'
      : 'Identifiers and evidence samples omitted. Aggregate results can still be sensitive.',
  };
  if (scope === 'full') return {...report, ...envelope, dataset};

  const pick = (source, keys) => Object.fromEntries(keys.map(key => [key, source[key]]));
  const summarize = result => {
    const summary = pick(result, ['name', 'accuracy', 'balanced_accuracy', 'macro_f1', 'train_rows', 'test_rows']);
    summary.evidence = pick(result.evidence, [
      'duplicate_patterns', 'duplicate_test_rows', 'group_overlap', 'group_test_count',
      'group_exposed_rows', 'time_violations',
    ]);
    if (result.partition) summary.partition = pick(result.partition, [
      'component_count', 'largest_component_rows', 'train_components', 'test_components',
      'requested_test_fraction', 'actual_test_fraction', 'search_attempts', 'search_limit',
    ]);
    return summary;
  };
  const repeated = report.repeated;
  const stats = summary => Object.fromEntries(['accuracy', 'balanced_accuracy', 'macro_f1'].map(key => [key, pick(summary[key], ['mean', 'sample_sd', 'min', 'max'])]));
  return {
    ...envelope,
    ...(repeated ? {repeated: {...pick(repeated, ['requested', 'completed', 'class_count', 'fixed_original']), skipped_count: repeated.skipped.length, summary: {original: stats(repeated.summary.original), alternative: stats(repeated.summary.alternative)}}} : {}),
    schema: {rows: report.schema.rows, column_count: report.schema.columns.length},
    config: {
      ...pick(report.config, ['strategy', 'seed', 'test_fraction', 'repeats']),
      group_selected: Boolean(report.config.group),
      time_selected: Boolean(report.config.time),
      existing_split_selected: Boolean(report.config.split),
    },
    model: report.model,
    fingerprint_method: report.fingerprint_method,
    original: summarize(report.original),
    alternative: summarize(report.alternative),
    findings: report.findings.map(finding => pick(finding, [
      'id', 'title', 'severity', 'count', 'unit', 'description', 'action', 'remaining',
    ])),
    limitations: [...report.limitations, 'Aggregate export omits dataset and column names, class labels, evidence samples and detailed preprocessing; it is not sufficient to reproduce a run.'],
  };
}

if (typeof module !== 'undefined' && module.exports) module.exports = {buildAuditExport};
