from keras.layers import Input, Dense, Reshape, Conv3DTranspose, BatchNormalization, LeakyReLU, Conv3D, ReLU
from keras.models import Model


def set_generator_64():
    """
        Generates one 3D model with only noise as input.
    """

    in_noise = Input(shape=(128,))                                                         # (None, 128)

    gen_model = Dense(8192)(in_noise)

    gen_model = Reshape((2, 2, 2, 1024))(gen_model)                                      # (None,2,2,2,1024)

    gen_model = Conv3DTranspose(512, 2, strides=2, padding='same')(gen_model)
    gen_model = BatchNormalization()(gen_model)
    gen_model = LeakyReLU(0.2)(gen_model)

    gen_model = Conv3DTranspose(256, 4, strides=2, padding='same')(gen_model)
    gen_model = BatchNormalization()(gen_model)
    gen_model = LeakyReLU(0.2)(gen_model)

    gen_model = Conv3DTranspose(128, 4, strides=2, padding='same')(gen_model)
    gen_model = BatchNormalization()(gen_model)
    gen_model = LeakyReLU(0.2)(gen_model)

    gen_model = Conv3DTranspose(64, 4, strides=2, padding='same')(gen_model)
    gen_model = BatchNormalization()(gen_model)
    gen_model = LeakyReLU(0.2)(gen_model)

    gen_model = Conv3DTranspose(32, 4, strides=2, padding='same')(gen_model)
    gen_model = BatchNormalization()(gen_model)
    gen_model = LeakyReLU(0.2)(gen_model)

    gen_model = Conv3D(1, 4, strides=1, padding='same')(gen_model)      # (None,64,64,64,1)
    gen_model = ReLU()(gen_model)

    generator_model = Model(inputs=in_noise, outputs=gen_model)


    return generator_model
