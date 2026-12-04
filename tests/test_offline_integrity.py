import unittest


class TestOfflineIntegrity(unittest.TestCase):
    def test_no_genai_in_requirements(self):
        with open("requirements.txt", encoding="utf-8") as f:
            content = f.read()
        self.assertNotIn("google-genai", content)
        self.assertNotIn("pypdf", content)
