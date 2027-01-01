def blur(row):
    # row: pixel brightnesses, left to right
    # return one value per pixel that has both neighbours
    # (len(row) - 2 of them)
    
    blur_row = []

    for i in range(len(row)):
        if i == 0 or i == len(row)-1:
            continue
        else:
            blur_row.append((row[i-1]+row[i]+row[i+1]) / 3)
    
    return blur_row
