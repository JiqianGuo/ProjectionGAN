"""Original WGAN-GP objective and update sequence."""
import keras
import tensorflow as tf
from .projections import get_proj_multi_tf_new, get_proj_multi_tf_lowpass



def discriminator_loss(real_vox, fake_vox):
    real_loss = tf.reduce_mean(real_vox)
    fake_loss = tf.reduce_mean(fake_vox)
    return fake_loss - real_loss


def generator_loss(fake_vox):
    return -tf.reduce_mean(fake_vox)


class WGanGP(keras.Model):
    def __init__(
            self,
            discriminator_2d,
            generator,
            discriminator_extra_steps=5,
            gp_w=10.0,
            latent_size=128,
            noise_dev=1.0,
    ):
        super().__init__()
        self.g_loss_fn = None
        self.d_loss_fn = None
        self.g_optimizer = None
        self.d_optimizer = None
        self.discriminator = discriminator_2d
        self.generator = generator
        self.d_steps = discriminator_extra_steps
        self.gp_w = gp_w
        self.latent_size = latent_size
        self.noise_dev = noise_dev

    def compile_gan(self, d_optimizer, g_optimizer, d_loss_fn, g_loss_fn):
        super().compile()
        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer
        self.d_loss_fn = d_loss_fn
        self.g_loss_fn = g_loss_fn

    def gradient_penalty_2d(self, batch_size, real_image, fake_image):
        alpha = tf.random.normal([batch_size, 1, 1, 1], 0.0, 1.0)
        diff = fake_image - real_image
        interpolated = real_image + alpha * diff

        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interpolated)
            pred = self.discriminator(interpolated, training=True)

        grads = gp_tape.gradient(pred, [interpolated])[0]
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]))
        gp = tf.reduce_mean((norm - 1.0) ** 2)
        return gp

    def train_step(self, data):
        inputs, _, _ = keras.utils.unpack_x_y_sample_weight(data)
        real_x, real_y, real_z = inputs
        batch_size = tf.shape(real_x)[0]

        # Train the discriminator
        for k in range(self.d_steps):
            with tf.GradientTape() as tape:
                noise_in = tf.random.normal([batch_size, self.latent_size], 0.0, self.noise_dev)
                fake_vox = self.generator([noise_in], training=True)
                fake_x, fake_y, fake_z = get_proj_multi_tf_new(fake_vox)
                fake_x_low, fake_y_low, fake_z_low = get_proj_multi_tf_lowpass(fake_vox)
                fake_logit_all_x = self.discriminator(fake_x, training=True)
                fake_logit_all_y = self.discriminator(fake_y, training=True)
                fake_logit_all_z = self.discriminator(fake_z, training=True)
                fake_logit_low_x = self.discriminator(fake_x_low, training=True)
                fake_logit_low_y = self.discriminator(fake_y_low, training=True)
                fake_logit_low_z = self.discriminator(fake_z_low, training=True)
                real_logit_x = self.discriminator(real_x, training=True)
                real_logit_y = self.discriminator(real_y, training=True)
                real_logit_z = self.discriminator(real_z, training=True)
                real_logit = (real_logit_x + real_logit_y + real_logit_z) / 3
                fake_logit = (fake_logit_all_x + fake_logit_all_y + fake_logit_all_z
                              + fake_logit_low_x + fake_logit_low_y + fake_logit_low_z) / 6

                d_cost = self.d_loss_fn(real_vox=real_logit, fake_vox=fake_logit)
                gp_x = self.gradient_penalty_2d(batch_size, real_x, fake_x_low)
                gp_y = self.gradient_penalty_2d(batch_size, real_y, fake_y_low)
                gp_z = self.gradient_penalty_2d(batch_size, real_z, fake_z_low)
                gp = (gp_x + gp_y + gp_z) / 3
                d_loss = d_cost + gp * self.gp_w

            d_gradient = tape.gradient(d_loss, self.discriminator.trainable_variables)
            self.d_optimizer.apply_gradients(zip(d_gradient, self.discriminator.trainable_variables))

        # Train the generator
        with tf.GradientTape() as tape:
            noise_in = tf.random.normal([batch_size, self.latent_size], 0.0, self.noise_dev)
            fake_vox = self.generator([noise_in], training=True)
            fake_x, fake_y, fake_z = get_proj_multi_tf_new(fake_vox)
            fake_x_low, fake_y_low, fake_z_low = get_proj_multi_tf_lowpass(fake_vox)
            gen_vox_logit_all_x = self.discriminator(fake_x, training=True)
            gen_vox_logit_all_y = self.discriminator(fake_y, training=True)
            gen_vox_logit_all_z = self.discriminator(fake_z, training=True)
            gen_vox_logit_low_x = self.discriminator(fake_x_low, training=True)
            gen_vox_logit_low_y = self.discriminator(fake_y_low, training=True)
            gen_vox_logit_low_z = self.discriminator(fake_z_low, training=True)
            gen_vox_logit = (gen_vox_logit_all_x + gen_vox_logit_all_y + gen_vox_logit_all_z
                             + gen_vox_logit_low_x + gen_vox_logit_low_y + gen_vox_logit_low_z) / 6
            g_loss = self.g_loss_fn(gen_vox_logit)

        gen_gradient = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(zip(gen_gradient, self.generator.trainable_variables))
        return {"d_loss": d_loss, "g_loss": g_loss}
