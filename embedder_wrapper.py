import numpy as np

class CustomEmbedder:
    def __init__(self, extractor):
        self.extractor = extractor
        
    def __call__(self, images):
        """
        Process a list of cropped images and return their features
        :param images: list of cropped images (BGR format)
        :return: numpy array of features, shape (len(images), feature_dim)
        """
        features = []
        for img in images:
            feat = self.extractor.extract(img)
            features.append(feat)
        return np.array(features)