def shrink(window):
    # window: 2x2 ear scores (a numpy array), four neighbouring spots of the detector's map
    # window[0] is its top row, window[1][1] its bottom-right spot
    # return one score for the whole window, for the map a quarter the size
    
    max_score = -1* 1e10

    for i in range(2):
        for j in range(2):
            if window[i][j] > max_score:
                max_score = window[i][j]
    
    return max_score

