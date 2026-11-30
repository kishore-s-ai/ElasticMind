
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engine.memory.memory_manager import DynamicMemoryManager


class TestDynamicMemoryManager(unittest.TestCase):

    def setUp(self):
        self.manager = DynamicMemoryManager(safety_reserve_gb=0.5)

    def mock_memory(self, available_gb):
        return SimpleNamespace(
            total=8 * (1024 ** 3),
            available=available_gb * (1024 ** 3)
        )

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_memory_snapshot(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(2.0)

        result = self.manager.get_memory_snapshot()

        self.assertEqual(result["available_ram_gb"], 2.0)
        self.assertEqual(result["usable_budget_gb"], 1.5)
        self.assertEqual(result["committed_memory_gb"], 0)

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_successful_allocation(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(2.0)

        result = self.manager.allocate("task_a", 0.5)

        self.assertTrue(result["success"])
        self.assertIn("task_a", self.manager.allocations)

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_rejects_insufficient_memory(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(1.0)

        result = self.manager.allocate("large_task", 0.8)

        self.assertFalse(result["success"])
        self.assertNotIn("large_task", self.manager.allocations)

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_rejects_duplicate_task(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(2.0)

        self.manager.allocate("task_a", 0.3)
        result = self.manager.allocate("task_a", 0.2)

        self.assertFalse(result["success"])
        self.assertEqual(self.manager.allocations["task_a"], 0.3)

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_successful_release(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(2.0)

        self.manager.allocate("task_a", 0.5)
        result = self.manager.release("task_a")

        self.assertTrue(result["success"])
        self.assertNotIn("task_a", self.manager.allocations)

    @patch("engine.memory.memory_manager.psutil.virtual_memory")
    def test_detects_overcommit_after_memory_drop(self, mock_virtual_memory):
        mock_virtual_memory.return_value = self.mock_memory(2.0)

        self.manager.allocate("task_a", 1.0)

        # Simulate available RAM dropping after allocation.
        mock_virtual_memory.return_value = self.mock_memory(1.0)

        result = self.manager.get_memory_snapshot()

        self.assertTrue(result["overcommitted"])

        allocation = self.manager.allocate("task_b", 0.1)

        self.assertFalse(allocation["success"])

    def test_rejects_invalid_allocation(self):
        with self.assertRaises(ValueError):
            self.manager.allocate("task_a", -0.5)

        with self.assertRaises(ValueError):
            self.manager.allocate("task_b", 0)

    def test_rejects_empty_task_name(self):
        with self.assertRaises(ValueError):
            self.manager.allocate("", 0.1)


if __name__ == "__main__":
    unittest.main()
