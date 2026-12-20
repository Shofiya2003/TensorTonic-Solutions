# Vector Addition

Adding two vectors pairs the values at the same position. If the third elements are $-5$ and $2$, the third output is $-3$. The other pairs can be added independently. That independence lets a GPU split the work across many programs.

## Where the result goes

The caller supplies three contiguous vectors of length $N$. Two hold the inputs $x$ and $y$. The third, called out, already has space for the result. Each position $i$ has one destination.

$$
\mathrm{out}[i] = x[i] + y[i], \qquad 0 \le i < N
$$

The launcher passes all three vectors to the kernel. The caller keeps a reference to the original output buffer and reads it after the kernel finishes. If a program writes the sums into a separate buffer, the caller still sees the old contents of out. Even a mathematically correct sum is useful only when it reaches the right destination.

## How programs share a vector

A Triton program works on a group of elements called a tile. A launch starts a grid of programs. The program's position in that grid identifies the tile it owns. A program can use multiple GPU threads to process its tile, so a tile of 1,024 elements does not require 1,024 threads.

For a tile width $B$, program $p$ begins at position $pB$. Its last possible position is $(p+1)B-1$. The next program begins exactly one position later. Adjacent tiles therefore leave no gaps and never overlap.

For a vector of length 2,050 with the starter's tile width of 1,024, the division looks like this.

| Program | Positions in the tile | Positions in the vector | Valid sums |
| --- | --- | --- | --- |
| 0 | 0 to 1,023 | 0 to 1,023 | 1,024 |
| 1 | 1,024 to 2,047 | 1,024 to 2,047 | 1,024 |
| 2 | 2,048 to 3,071 | 2,048 and 2,049 | 2 |

The first two programs cover 2,048 elements. Rounding the number of programs down would leave the last two sums unwritten. Rounding up gives enough programs, but now the last program has more positions than there are values left.

## Why the last tile needs a mask

A mask answers a separate question for every position in a tile. Does this position belong to the vector? In the final tile above, the first two answers are true and the other 1,022 are false.

* Each input read needs that check because a masked output write cannot undo an invalid read.
* The output write also needs the check. An extra position has no destination even if it happens to contain a zero.
* When the length is an exact multiple of the tile width, every position in the last tile is valid.

The value held by an inactive position does not affect a valid sum here. Each addition uses only the two inputs at its own position. A reduction works differently because it combines many positions into a single answer. In that setting an inactive value could change the answer for everyone.

## A six-element example

Use a smaller tile width of four to see the boundary. Let $x=[3,-2,5,1,4,-7]$ and $y=[1,2,-6,8,-3,2]$.

| Program | Positions | Input pairs | Sums written |
| --- | --- | --- | --- |
| 0 | 0 to 3 | (3, 1), (-2, 2), (5, -6), (1, 8) | 4, 0, -1, 9 |
| 1 | 4 and 5 | (4, -3), (-7, 2) | 1, -5 |

The second program also has positions 6 and 7 in its tile. Both fall beyond the end of the vector. Its first valid sum belongs at position 4 even though it is the first sum that program computes.

The final vector is $[4,0,-1,9,1,-5]$. Either program can finish first. Neither reads the other program's output, so their order cannot change the result.

## What an addition costs

Each float32 value occupies four bytes. One output requires two input values and one output write. That gives eight bytes read and four bytes written for a single floating-point addition. Scaling an input before adding would introduce a multiplication, which is a different operation.

Arithmetic intensity measures how much arithmetic is done per byte of data. For these vectors it is

$$
\frac{1\text{ addition}}{12\text{ bytes}} \approx 0.083\text{ floating-point operations per byte}.
$$

A full tile of 1,024 sums therefore accounts for 12 KiB of useful data. This count describes what the program reads and writes. Caches, alignment and the way the hardware groups nearby accesses affect actual device memory traffic.

## Why neighboring positions matter

When nearby threads request neighboring values, the GPU can often serve them together. This is called coalescing. Reading every fourth element spreads the same number of values across a larger address range and may require more memory requests.

A large vector offers very little arithmetic to do for each byte moved, so memory bandwidth often limits throughput. With a very short vector, the time to launch the kernel can outweigh the time to move the values. A timing from one vector length therefore tells us little about the best tile width at another length.

## Common mistakes

* **Starting every tile at zero.** Several programs then write the same first positions while later positions remain untouched.
* **Using the tile width as the vector length.** A tile can contain valid and invalid positions at the same time. The last valid index is $N-1$.
* **Writing into an input.** The input changes and the caller's output buffer is still missing its sums. Check which buffer changes even when the arithmetic looks right.