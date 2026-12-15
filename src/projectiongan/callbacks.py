"""Training previews and generator snapshots with the original zero-based schedule."""
from pathlib import Path
import keras
import numpy as np
from matplotlib import pyplot as plt


class GANMonitor(keras.callbacks.Callback):
    def __init__(self, output, test_images, config):
        super().__init__()
        self.output = Path(output)
        self.test_images = test_images
        self.config = config
        self.gen_loss = []
        self.dis_loss = []

    def on_epoch_end(self, epoch, logs=None):
        idx = np.random.randint(0, self.test_images[0].shape[0], 1)
        reference = [images[idx].squeeze() for images in self.test_images]
        volumes = []
        for _ in range(2):
            noise = np.random.normal(0.0, self.config.noise_std, (1, self.config.latent_size))
            volumes.append(np.asarray(self.model.generator.predict([noise], verbose=0).squeeze(), dtype=bool))
        # Retain nonzero-to-Boolean preview conversion, distinct from prediction's >0.5.
        projections = [np.rot90(np.sum(volume, axis=axis)).astype(bool)
                       for volume in volumes for axis in range(3)]
        figure, axes = plt.subplots(3, 3)
        for axis, image in zip(axes.ravel(), projections + reference):
            axis.axis('off')
            axis.imshow(image, cmap='Greys')
        figure.savefig(self.output / 'test_plot' / f'test_plot_{epoch}.jpg')
        plt.close(figure)
        if epoch % self.config.save_every == 0:
            self.model.generator.save(self.output / 'model' / f'model_{epoch}.h5')
        logs = logs or {}
        self.gen_loss.append(float(logs['g_loss']))
        self.dis_loss.append(float(logs['d_loss']))
        if epoch % 5 == 0:
            figure, axis = plt.subplots()
            axis.plot(self.gen_loss, label='g_loss')
            axis.plot(self.dis_loss, label='d_loss')
            axis.set(xlabel='Epoch', ylabel='Loss')
            axis.legend()
            figure.savefig(self.output / 'model_loss' / f'Model_loss_{epoch}.png')
            plt.close(figure)
