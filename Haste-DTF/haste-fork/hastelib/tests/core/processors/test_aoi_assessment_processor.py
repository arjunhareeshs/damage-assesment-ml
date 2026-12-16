# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Targeted unit tests for AoiAssessmentPreprocessor and Postprocessor."""

import unittest
from unittest.mock import MagicMock, patch

import hastegeo.core.processors.aoi_assessment as aoi_proc
from hastegeo.core.models.projects import (
    AoiAssessmentStatus,
    BatchStatus,
    BuildingResultStatus,
)


class TestAoiAssessmentPreprocessor(unittest.TestCase):
    def test_send_to_queue_puts_message(self):
        with patch.object(aoi_proc, "AzureQueueHandler") as mock_q:
            pre = aoi_proc.AoiAssessmentPreprocessor("ast-test-123")
            msg = pre.send_to_queue()

            self.assertEqual(msg["assessment_id"], "ast-test-123")
            pre.queue_client.put_message.assert_called_once()


class TestAoiAssessmentPostprocessor(unittest.TestCase):
    @patch.object(aoi_proc, "UnifiedRunner")
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc, "assessment_store")
    def test_cancelling_flow(self, mock_store, mock_queue, mock_runner):
        mock_store.get_assessment.return_value = {
            "assessment_id": "ast-cancel-1",
            "status": AoiAssessmentStatus.CANCELLING.value,
        }
        mock_store.get_batches.return_value = [
            {
                "batch_id": "b-1",
                "status": BatchStatus.RUNNING.value,
                "runner_job_id": "job-1",
                "runner_task_id": "task-1",
            }
        ]

        post = aoi_proc.AoiAssessmentPostprocessor("ast-cancel-1")
        post.process()

        mock_store.update_assessment_status.assert_called_with(
            "ast-cancel-1",
            AoiAssessmentStatus.CANCELLED.value,
            conn=None,
        )

    @patch.object(aoi_proc, "UnifiedRunner")
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc, "imagery_for_aoi", return_value=[])
    @patch.object(aoi_proc, "assessment_store")
    def test_fails_when_no_imagery_covers_aoi(
        self, mock_store, mock_imagery, mock_queue, mock_runner
    ):
        mock_store.missing_schema_tables.return_value = []
        mock_store.get_assessment.return_value = {
            "assessment_id": "ast-noimg-1",
            "image_layer_id": "layer-1",
            "aoi_geometry": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]]},
            "status": AoiAssessmentStatus.SUBMITTED.value,
        }

        post = aoi_proc.AoiAssessmentPostprocessor("ast-noimg-1")
        post.process()

        mock_store.update_assessment_status.assert_any_call(
            "ast-noimg-1",
            AoiAssessmentStatus.FAILED.value,
            conn=None,
            error="no imagery covers this AOI",
            eligible_buildings=0,
            total_units=0,
        )

    @patch.object(aoi_proc, "UnifiedRunner")
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc.postgis_query, "count_buildings_in_aoi", return_value=0)
    @patch.object(aoi_proc, "imagery_for_aoi", return_value=[{"imagery_id": "img1"}])
    @patch.object(aoi_proc, "assessment_store")
    def test_completes_with_zero_results_when_no_buildings(
        self, mock_store, mock_imagery, mock_query, mock_queue, mock_runner
    ):
        mock_store.missing_schema_tables.return_value = []
        mock_store.get_assessment.return_value = {
            "assessment_id": "ast-nobldg-1",
            "image_layer_id": "layer-1",
            "aoi_geometry": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]]},
            "status": AoiAssessmentStatus.SUBMITTED.value,
        }

        post = aoi_proc.AoiAssessmentPostprocessor("ast-nobldg-1")
        post.process()

        mock_store.update_assessment_status.assert_any_call(
            "ast-nobldg-1",
            AoiAssessmentStatus.COMPLETED.value,
            conn=None,
            eligible_buildings=0,
            total_units=0,
            completed_units=0,
            failed_units=0,
        )
        # A finished assessment is not re-enqueued.
        mock_queue.return_value.put_message.assert_not_called()


_RUN_CFG = {"max_concurrent_batches": 2, "max_attempts": 3, "lease_seconds": 600}


def _running_ast(**extra):
    ast = {
        "assessment_id": "ast-run-1",
        "status": AoiAssessmentStatus.RUNNING.value,
        "config": dict(_RUN_CFG),
    }
    ast.update(extra)
    return ast


def _running_batch(batch_id, task_id):
    return {
        "batch_id": batch_id,
        "status": BatchStatus.RUNNING.value,
        "runner_job_id": "job-1",
        "runner_task_id": task_id,
    }


@patch.object(aoi_proc, "UnifiedRunner")
@patch.object(aoi_proc, "AzureQueueHandler")
@patch.object(aoi_proc, "assessment_store")
class TestRunningIsolation(unittest.TestCase):
    def _post(self, mock_store, batches, ast=None):
        mock_store.get_assessment.return_value = ast or _running_ast()
        mock_store.get_batches.return_value = batches
        mock_store.unit_status_counts.return_value = {}
        post = aoi_proc.AoiAssessmentPostprocessor("ast-run-1")
        self.status = post.config.get_status_types()
        return post

    def _final_statuses(self, mock_store):
        return [c.args[1] for c in mock_store.update_assessment_status.call_args_list]

    def test_status_check_error_skips_only_that_batch(self, mock_store, mock_queue, mock_runner):
        post = self._post(
            mock_store, [_running_batch("b-1", "t-1"), _running_batch("b-2", "t-2")]
        )
        runner = mock_runner.return_value
        runner.get_task_status.side_effect = [RuntimeError("docker daemon hiccup"), "running"]
        post.process()

        # b-1 not renewed (its lease will expire and retry it); b-2 still renewed
        mock_store.renew_batch_lease.assert_called_once_with(
            "b-2", lease_seconds=600, conn=None
        )
        self.assertNotIn(AoiAssessmentStatus.FAILED.value, self._final_statuses(mock_store))
        self.assertIn(AoiAssessmentStatus.RUNNING.value, self._final_statuses(mock_store))

    def test_bad_evidence_line_is_skipped(self, mock_store, mock_queue, mock_runner):
        post = self._post(mock_store, [_running_batch("b-1", "t-1")])
        runner = mock_runner.return_value
        runner.get_task_status.return_value = self.status.COMPLETED.value
        good = (
            '{"building_id": "x", "unit_id": "u", "probs": [1,0,0,0,0], "class": 0,'
            ' "confidence": 1.0, "coverage_fraction": 1.0}'
        )
        runner.get_filecontent_from_task.side_effect = lambda job_id, task_id, filename: (
            '{"units": []}' if filename == aoi_proc.MANIFEST_FILENAME
            else good + "\n{not json\n" + '{"building_id": "y"}\n'
        )
        post.process()

        rows = mock_store.upsert_prediction_evidence.call_args[0][1]
        self.assertEqual([r["building_id"] for r in rows], ["x"])
        mock_store.update_batch_status.assert_any_call(
            "b-1", BatchStatus.COMPLETED.value, conn=None
        )
        mock_store.requeue_or_fail_batch.assert_not_called()
        self.assertNotIn(AoiAssessmentStatus.FAILED.value, self._final_statuses(mock_store))

    def test_unreadable_manifest_requeues_batch(self, mock_store, mock_queue, mock_runner):
        post = self._post(mock_store, [_running_batch("b-1", "t-1")])
        runner = mock_runner.return_value
        runner.get_task_status.return_value = self.status.COMPLETED.value
        runner.get_filecontent_from_task.return_value = "{truncated"
        post.process()

        mock_store.requeue_or_fail_batch.assert_called_once()
        self.assertEqual(mock_store.requeue_or_fail_batch.call_args[0][0], "b-1")
        self.assertNotIn(AoiAssessmentStatus.FAILED.value, self._final_statuses(mock_store))

    def test_ingest_error_requeues_batch_not_assessment(self, mock_store, mock_queue, mock_runner):
        post = self._post(mock_store, [_running_batch("b-1", "t-1")])
        runner = mock_runner.return_value
        runner.get_task_status.return_value = self.status.COMPLETED.value
        runner.get_filecontent_from_task.return_value = '{"units": []}'
        mock_store.apply_unit_results.side_effect = RuntimeError("db write failed")
        post.process()

        mock_store.requeue_or_fail_batch.assert_called_once()
        runner.cleanup_task.assert_called_once_with(job_id="job-1", task_id="t-1")
        self.assertNotIn(AoiAssessmentStatus.FAILED.value, self._final_statuses(mock_store))


class TestSchemaCheck(unittest.TestCase):
    @patch.object(aoi_proc, "UnifiedRunner")
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc, "assessment_store")
    def test_missing_table_fails_run_up_front_with_clear_error(
        self, mock_store, mock_queue, mock_runner
    ):
        mock_store.get_assessment.return_value = {
            "assessment_id": "ast-s",
            "status": AoiAssessmentStatus.SUBMITTED.value,
        }
        mock_store.missing_schema_tables.return_value = ["hg_damage_results"]
        mock_store.schema_error_message.return_value = "schema incomplete: hg_damage_results"
        aoi_proc.AoiAssessmentPostprocessor("ast-s").process()

        mock_store.update_assessment_status.assert_any_call(
            "ast-s", AoiAssessmentStatus.FAILED.value, conn=None,
            error="schema incomplete: hg_damage_results",
        )


class TestCancelCascade(unittest.TestCase):
    @patch.object(aoi_proc, "UnifiedRunner")
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc, "assessment_store")
    def test_pending_and_unstarted_running_batches_are_closed(
        self, mock_store, mock_queue, mock_runner
    ):
        mock_store.get_assessment.return_value = {
            "assessment_id": "ast-c",
            "status": AoiAssessmentStatus.CANCELLING.value,
        }
        mock_store.get_batches.return_value = [
            {"batch_id": "b-p", "status": BatchStatus.PENDING.value},
            # claimed, but no runner task recorded yet
            {"batch_id": "b-r", "status": BatchStatus.RUNNING.value},
        ]
        aoi_proc.AoiAssessmentPostprocessor("ast-c").process()

        mock_store.update_batch_status.assert_any_call(
            "b-p", BatchStatus.SKIPPED.value, error="assessment cancelled", conn=None
        )
        mock_store.update_batch_status.assert_any_call(
            "b-r", BatchStatus.FAILED.value, error="assessment cancelled", conn=None
        )
        mock_runner.return_value.cleanup_task.assert_not_called()


class TestSweeper(unittest.TestCase):
    @patch.object(aoi_proc, "AzureQueueHandler")
    @patch.object(aoi_proc, "assessment_store")
    def test_reenqueues_each_stale_assessment(self, mock_store, mock_queue):
        mock_store.claim_stale_assessments.return_value = ["ast-1", "ast-2"]
        put = mock_queue.return_value.put_message
        put.side_effect = [RuntimeError("queue down"), None]

        ids = aoi_proc.sweep_stale_assessments(stale_seconds=900)

        self.assertEqual(ids, ["ast-1", "ast-2"])
        mock_store.claim_stale_assessments.assert_called_once_with(900)
        # one failed send does not stop the rest
        self.assertEqual(put.call_count, 2)
        self.assertIn('"ast-2"', put.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
