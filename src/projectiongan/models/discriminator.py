from keras.layers import Input, Conv2D, LeakyReLU
from keras.models import Model


def set_discriminator_64():
    """
    2D discriminator receives 1 2D image.
    """

    in_img = Input(shape=(64, 64, 1), name='input image')                          # (None,64,64,1)

    dis_1 = Conv2D(16, 4, strides=1, padding='same')(in_img)        # (None,64,64,16)
    dis_1 = LeakyReLU(0.2)(dis_1)

    dis_1 = Conv2D(32, 4, strides=2, padding='same')(dis_1)      # (None,32,32,32)
    dis_1 = LeakyReLU(0.2)(dis_1)

    dis_1 = Conv2D(64, 4, strides=2, padding='same')(dis_1)     # (None,16,16,64)
    dis_1 = LeakyReLU(0.2)(dis_1)

    dis_1 = Conv2D(128, 4, strides=2, padding='same')(dis_1)     # (None,8,8,128)
    dis_1 = LeakyReLU(0.2)(dis_1)

    dis_1 = Conv2D(256, 4, strides=2, padding='same')(dis_1)     # (None,4,4,256)
    dis_1 = LeakyReLU(0.2)(dis_1)

    dis_1 = Conv2D(1, 4, strides=2, padding='valid')(dis_1)       # (None,1,1,1)

    discriminator_model = Model(inputs=in_img, outputs=dis_1)


    return discriminator_model
