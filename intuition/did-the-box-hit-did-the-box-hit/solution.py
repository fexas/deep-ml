def overlap(box, truth):
    # box: the detector's box, [left, top, right, bottom] in squares from the photo's top-left corner
    # truth: the true box around the thing, the same way
    # return how good the box is: 1 when it's spot on, 0 when it misses completely
    
    lx = max(box[0],truth[0])
    ty = max(box[1],truth[1])
    rx = min(box[2],truth[2])
    bt = min(box[3],truth[3])

    insert_area = 0
    if lx < rx and ty < bt:
        insert_area = (rx - lx) * (bt - ty)

    union_area = (box[2] - box[0]) * (box[3] - box[1]) + (truth[2] - truth[0]) * (truth[3] - truth[1]) - insert_area

    return insert_area / union_area
