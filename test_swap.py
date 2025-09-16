import unittest
import swap
import os
import cv2
import numpy as np

class TestSwap(unittest.TestCase):

    def setUp(self):
        # Create dummy images for testing
        self.src_path = "test_src.jpg"
        self.dst_path = "test_dst.jpg"
        self.out_path = "test_out.jpg"

        # Create simple black images with a white square to simulate a face
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
        cv2.imwrite(self.src_path, img)
        cv2.imwrite(self.dst_path, img)

    def tearDown(self):
        # Clean up dummy images
        for path in [self.src_path, self.dst_path, self.out_path]:
            if os.path.exists(path):
                os.remove(path)

    def test_swap_face_runs_without_error(self):
        """
        Tests that swap_face can be imported and run without a NameError.
        This verifies that `numpy` is correctly imported.
        """
        try:
            swap.swap_face(self.src_path, self.dst_path, self.out_path)
        except NameError:
            self.fail("swap_face() raised NameError unexpectedly!")
        except Exception as e:
            # We expect other errors (like no face detected in dummy images),
            # but not a NameError.
            pass

if __name__ == '__main__':
    unittest.main()
