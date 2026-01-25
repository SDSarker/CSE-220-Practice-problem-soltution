import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

INF = 8

def plot(
        signal, 
        title=None, 
        y_range=(-1, 3), 
        figsize = (8, 3),
        x_label='n (Time Index)',
        y_label='x[n]',
        saveTo=None
    ):
    plt.figure(figsize=figsize)
    plt.xticks(np.arange(-INF, INF + 1, 1))
    
    y_range = (y_range[0], max(np.max(signal), y_range[1]) + 1)
    # set y range of 
    plt.ylim(*y_range)
    plt.stem(np.arange(-INF, INF + 1, 1), signal)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True)
    if saveTo is not None:
        plt.savefig(saveTo)
    # plt.show()

def init_signal():
    return np.zeros(2 * INF + 1)


def time_scale_signal(x : np.ndarray, k : int) -> np.ndarray:
    if k==1 :
        return x
    temp=np.zeros_like(x)
    
    second_half=x[INF:]
    x=np.flip(x)
    first_half=x[INF+1:]
    first_half=np.flip(first_half)
    

    right_slot=temp[INF::k]
    temp[INF::k]=second_half[:len(right_slot):]
    
    left_slot=temp[:INF:k]
    temp[INF-k::-k]=first_half[INF-1:INF-len(left_slot):-1]
    return temp
    
# 0 0 0.5 0 0 2 0 0 1 0 0 0.5 0 0 1 0 0

def time_scale_signal_interpolate(x: np.ndarray, k: int) -> np.ndarray:

    ###skip marsi
    temp = np.zeros_like(x, dtype=float)
    center = 8
    
    # 1. Place the original samples into their new 'stretched' positions
    # We calculate which indices in 'x' will still fit in 'temp' after scaling
    for i in range(len(x)):
        # New position relative to center
        new_idx = center + (i - center) * k
        if 0 <= new_idx < len(x):
            temp[new_idx] = x[i]
            
    
    for i in range(len(x)):
        idx_a = center + (i - center) * k
        idx_b = center + (i + 1 - center) * k
        
        
        if 0 <= idx_a < len(x) and 0 <= idx_b < len(x):
            # The gap is between idx_a and idx_b
            avg_value = (temp[idx_a] + temp[idx_b]) / 2
            # Fill all indices strictly between idx_a and idx_b
            temp[idx_a + 1 : idx_b] = avg_value
            
    return temp


def main():
    img_root = '.'
    signal = init_signal()
    signal[INF] = 1
    signal[INF+1] = .5
    signal[INF-1] = 2
    signal[INF + 2] = 1
    signal[INF - 2] = .5

    plot(signal, title='Original Signal(x[n])', saveTo=f'{img_root}/x[n].png')
    plot(time_scale_signal(signal, 3), title='x[n/3]', saveTo=f'{img_root}/x[n divided by 3].png')
    plot(time_scale_signal(signal, 1), title='x[n/1]', saveTo=f'{img_root}/x[n divided by 1].png')
    plot(time_scale_signal_interpolate(signal, 3), title='x[n/3] with interpolation', saveTo=f'{img_root}/x[n divided by 3]_with_interpolation.png')
    plot(time_scale_signal_interpolate(signal, 1), title='x[n/1] with interpolation', saveTo=f'{img_root}/x[n divided by 1]_with_interpolation.png')

main()


# if k==1 : 
    #     return x
    # temp=np.zeros_like(x)

    # right_slot=temp[8::k]
    # temp[8::k]=x[8:8+right_slot.size:]
    # print(temp)

    # left_slot=temp[8-k::-k]
    # print(left_slot.size)
    # temp[8-k::-k]=x[7:7-left_slot.size:-1]
    # print(temp)

    # return temp