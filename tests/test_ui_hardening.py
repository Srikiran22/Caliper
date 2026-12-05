import tomllib
import unittest

from workbench.ui.theme import sanitize_error_message


class TestUIHardening(unittest.TestCase):
    def test_client_configuration_security(self):
        with open(".streamlit/config.toml", "rb") as f:
            cfg = tomllib.load(f)
        self.assertIn("client", cfg, "config.toml must define [client] block")
        self.assertEqual(cfg["client"].get("toolbarMode"), "minimal")
        self.assertFalse(cfg["client"].get("showErrorDetails", True))

    def test_sanitize_error_message_redacts_internal_paths(self):
        sanitized = sanitize_error_message("C:/Users/Internal/Secret/data.csv not found on system")
        self.assertIn("[path redacted]", sanitized)
        self.assertNotIn("C:/Users/Internal/Secret", sanitized)


if __name__ == "__main__":
    unittest.main()
