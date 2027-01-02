def between(square, fx, fy):
    # square: the 4 old pixels around the new one (a 2x2 numpy array): square[0] the top two, square[1] the bottom two
    # fx: how far across the new pixel sits, 0 at the left pixels to 1 at the right ones
    # fy: how far down it sits, 0 at the top pixels to 1 at the bottom ones
    # return the new pixel's brightness
    
    w_00 = (1-fx) * (1-fy)
    w_10 = (1-fx) * fy
    w_01 = fx * (1-fy)
    w_11 = fx * fy

    new_pixel = w_00 * square[0][0] + w_01 * square[0][1] + w_10 * square[1][0] + w_11 * square[1][1]

    return new_pixel
