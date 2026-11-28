const test = require('node:test');
const assert = require('node:assert/strict');
const {buildAuditExport} = require('../app/static/report.js');

const secret = 'PRIVATE_CANARY';
const result = {
  name: 'Existing split', accuracy: .9, balanced_accuracy: .8, macro_f1: .7,
  train_rows: 30, test_rows: 10,
  train_classes: {[secret]: 30}, test_classes: {[secret]: 10},
  preprocessing: {numeric_features: [secret]},
  evidence: {duplicate_patterns: 1, duplicate_test_rows: 2, duplicate_examples: [7],
    group_overlap: 1, group_examples: [secret], group_test_count: 3, group_exposed_rows: 2, time_violations: null},
  partition: {component_count: 5, largest_component_rows: 8, train_components: 4,
    test_components: 1, requested_test_fraction: .25, actual_test_fraction: .25,
    search_attempts: 1, search_limit: 64, future_field: secret},
  future_field: secret,
};
const report = {
  schema: {rows: 40, columns: [{name: secret}]},
  config: {target: secret, group: secret, time: '', split: secret, strategy: 'joint', seed: 42, test_fraction: .25},
  model: 'Random forest', fingerprint_method: 'exact-normalized-v1',
  original: result, alternative: result,
  findings: [{id: 'GRP-01', title: 'Group overlap', severity: 'critical', count: 1,
    unit: 'shared groups', description: 'Review', action: 'Group split', remaining: 0, examples: [secret]}],
  limitations: ['Different test sets.'], features: [secret], target_candidates: [{column: secret}],
  future_field: secret,
};
const at = '2026-01-01T00:00:00.000Z';

test('full export retains evidence and exact configuration', () => {
  const output = buildAuditExport(report, secret, 'full', at);
  assert.equal(output.report_version, 1);
  assert.equal(output.scope, 'full');
  assert.equal(output.dataset, secret);
  assert.equal(output.exported_at, at);
  for (const key of Object.keys(report)) assert.deepEqual(output[key], report[key]);
});

test('aggregate export allowlists metrics and omits identifiers and unknown fields', () => {
  const output = buildAuditExport(report, secret, 'aggregate', at);
  assert.equal(output.scope, 'aggregate');
  assert.equal(output.original.accuracy, .9);
  assert.equal(output.original.evidence.duplicate_test_rows, 2);
  assert.equal(output.alternative.partition.component_count, 5);
  assert.equal(output.config.existing_split_selected, true);
  assert.equal(output.findings[0].remaining, 0);
  assert.equal(output.findings[0].action, 'Group split');
  assert.equal(output.schema.column_count, 1);
  assert.equal(output.original.evidence.time_violations, null);
  assert.ok(!JSON.stringify(output).includes(secret));
  assert.ok(!('duplicate_examples' in output.original.evidence));
  assert.ok(!('examples' in output.findings[0]));
  assert.ok(!('target_candidates' in output));
  assert.equal(report.original.evidence.group_examples[0], secret);
});

test('aggregate export supports non-joint audits and rejects invalid scope', () => {
  const {partition, ...nonJoint} = result;
  const output = buildAuditExport({...report, original: nonJoint, alternative: nonJoint}, secret, 'aggregate', at);
  assert.ok(!('partition' in output.alternative));
  assert.throws(() => buildAuditExport(report, secret, 'unknown', at), /Unknown report scope/);
});

test('aggregate repeated statistics do not export run details or unknown fields', () => {
  const stat = {mean: .8, sample_sd: null, min: .8, max: .8, unknown: secret};
  const summary = {accuracy: stat, balanced_accuracy: stat, macro_f1: stat, unknown: secret};
  const repeated = {requested: 3, completed: 1, class_count: 2, fixed_original: true,
    skipped: [{seed: 5, reason: secret}, {seed: 6, reason: secret}],
    runs: [{secret}], summary: {original: summary, alternative: summary}, unknown: secret};
  const output = buildAuditExport({...report, repeated}, secret, 'aggregate', at);
  assert.equal(output.repeated.skipped_count, 2);
  assert.equal(output.repeated.summary.original.accuracy.sample_sd, null);
  assert.ok(!JSON.stringify(output).includes(secret));
  assert.ok(!('runs' in output.repeated));
});
