"""Confirm that the offline edition never forwards instructions."""
import unittest
import language_adapter as adapter

class LocalFields(unittest.TestCase):
    def test_disabled(self):
        self.assertFalse(adapter.available())
        with self.assertRaises(ValueError):
            adapter.parse_instruction("find a chair")

    def test_fields(self):
        self.assertEqual(adapter.validate_result('{"room":null,"object":"chair"}'), ("", "chair"))
        with self.assertRaises(ValueError):
            adapter.validate_result('{"room":null,"object":""}')

if __name__ == "__main__":
    unittest.main()
