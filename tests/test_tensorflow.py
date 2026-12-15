"""Optional numeric projection and small-model training checks."""
import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow is not installed.')
class TensorFlowTests(unittest.TestCase):
    def test_projection_values_and_gradients(self):
        import tensorflow as tf
        from projectiongan.projections import get_proj_multi_tf_new, get_proj_multi_tf_lowpass
        array = np.linspace(0, 0.2, 2 * 4**3, dtype=np.float32).reshape(2, 4, 4, 4, 1)
        variable = tf.Variable(array)
        for function, gain in ((get_proj_multi_tf_new, 0.3), (get_proj_multi_tf_lowpass, 8)):
            with tf.GradientTape() as tape:
                projections = function(variable)
                objective = sum(tf.reduce_sum(view) for view in projections)
            for axis, result in zip((1, 2, 3), projections):
                reference = np.rot90(np.tanh(gain * array.sum(axis=axis)), axes=(1, 2)) * 2 - 1
                np.testing.assert_allclose(result.numpy(), reference, rtol=1e-5, atol=1e-6)
            gradient = tape.gradient(objective, variable).numpy()
            self.assertTrue(np.isfinite(gradient).all())
            self.assertGreater(np.abs(gradient).sum(), 0)

    def test_original_network_shapes(self):
        import keras
        from projectiongan.models.generator import set_generator_64
        from projectiongan.models.discriminator import set_discriminator_64
        keras.backend.clear_session()
        generator = set_generator_64()
        self.assertEqual(generator.input_shape, (None, 128))
        self.assertEqual(generator.output_shape, (None, 64, 64, 64, 1))
        self.assertEqual(generator.layers[-1].__class__.__name__, 'ReLU')
        discriminator = set_discriminator_64()
        self.assertEqual(discriminator.output_shape, (None, 1, 1, 1))
        keras.backend.clear_session()

    def test_train_step_unpacking_and_single_sample_batch(self):
        import keras
        import tensorflow as tf
        from projectiongan.wgan import WGanGP, discriminator_loss, generator_loss
        for size in (1, 3):
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            latent = keras.Input((128,))
            volume = keras.layers.Reshape((2, 2, 2, 1))(
                keras.layers.Dense(8, activation='softplus')(latent))
            generator = keras.Model(latent, volume)
            image = keras.Input((2, 2, 1))
            score = keras.layers.Dense(1)(keras.layers.Flatten()(image))
            discriminator = keras.Model(image, score)
            gan = WGanGP(discriminator, generator, discriminator_extra_steps=1)
            gan.compile_gan(keras.optimizers.RMSprop(0.0002), keras.optimizers.RMSprop(0.0002),
                            discriminator_loss, generator_loss)
            before = [weight.numpy().copy() for weight in generator.trainable_weights]
            views = [tf.ones((size, 2, 2, 1)) for _ in range(3)]
            history = gan.fit(x=views, batch_size=size, epochs=1, verbose=0)
            self.assertTrue(np.isfinite(history.history['d_loss']).all())
            self.assertTrue(np.isfinite(history.history['g_loss']).all())
            self.assertTrue(any(np.any(old != new.numpy())
                                for old, new in zip(before, generator.trainable_weights)))
        keras.backend.clear_session()


if __name__ == '__main__':
    unittest.main()
