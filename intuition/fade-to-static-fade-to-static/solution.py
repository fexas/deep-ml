def blend(picture, noise, noise_weight):
    # picture, noise: 16 pixels each, both spread 1, unrelated
    # noise_weight: 0 = all picture, 1 = all noise; the noise goes in times this
    # return the 16 blended pixels, still spread 1
    picture_weight = (1-noise_weight**2)**(1/2)
    
    return [picture_weight * pic + noise_weight * noi for pic, noi in zip(picture, noise)]
