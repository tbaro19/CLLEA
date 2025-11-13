import unittest
from src.data.climage_loader import load_climage_data
from src.data.preprocessor import preprocess_data

class TestDataLoadingAndPreprocessing(unittest.TestCase):

    def test_load_climage_data(self):
        data = load_climage_data()
        self.assertIsNotNone(data)
        self.assertGreater(len(data), 0)

    def test_preprocess_data(self):
        raw_data = load_climage_data()
        processed_data = preprocess_data(raw_data)
        self.assertIsNotNone(processed_data)
        self.assertEqual(len(processed_data), len(raw_data))  # Ensure the length remains the same
        # Add more assertions based on preprocessing specifics if needed

if __name__ == '__main__':
    unittest.main()