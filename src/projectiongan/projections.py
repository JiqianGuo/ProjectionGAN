"""Differentiable dual projections, preserving the original tanh gains."""
import tensorflow as tf


def get_proj_multi_tf_new(vox_set):
    # return projections of vox set along x, y and z-axis
    sum_x = tf.reduce_sum(vox_set, axis=1)
    sum_y = tf.reduce_sum(vox_set, axis=2)
    sum_z = tf.reduce_sum(vox_set, axis=3)
    vox_proj_x = tf.math.tanh(0.3 * sum_x)
    vox_proj_y = tf.math.tanh(0.3 * sum_y)
    vox_proj_z = tf.math.tanh(0.3 * sum_z)
    vox_proj_x = tf.image.rot90(vox_proj_x)
    vox_proj_y = tf.image.rot90(vox_proj_y)
    vox_proj_z = tf.image.rot90(vox_proj_z)
    vox_proj_x = vox_proj_x * 2 - 1
    vox_proj_y = vox_proj_y * 2 - 1
    vox_proj_z = vox_proj_z * 2 - 1
    return vox_proj_x, vox_proj_y, vox_proj_z


def get_proj_multi_tf_lowpass(vox_set):
    # return projections of vox set along x, y and z-axis
    sum_x = tf.reduce_sum(vox_set, axis=1)
    sum_y = tf.reduce_sum(vox_set, axis=2)
    sum_z = tf.reduce_sum(vox_set, axis=3)
    vox_proj_x = tf.math.tanh(8 * sum_x)
    vox_proj_y = tf.math.tanh(8 * sum_y)
    vox_proj_z = tf.math.tanh(8 * sum_z)
    vox_proj_x = tf.image.rot90(vox_proj_x)
    vox_proj_y = tf.image.rot90(vox_proj_y)
    vox_proj_z = tf.image.rot90(vox_proj_z)
    vox_proj_x = vox_proj_x * 2 - 1
    vox_proj_y = vox_proj_y * 2 - 1
    vox_proj_z = vox_proj_z * 2 - 1
    return vox_proj_x, vox_proj_y, vox_proj_z
