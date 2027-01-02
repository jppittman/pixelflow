# Images of a coordinate map on a demanded lattice

A field reads a tuple of producers at each point in a finite rectangle.
Two points can share one evaluation when the producer values agree at
both points for every binding of the other inputs. Composition preserves
that agreement, including through an opaque pointwise reader.

A physical image supplies an address, a producer domain and a way to
evaluate a representative. For every requested point p and binding u,

    read(build(u), address(p)) = field(p, u).

A constant uses one point. Axis projections use one row or column.
For an integer cell of width d, the address is floor(i/d) and the
representative is d times that address. The final cell may be short.
For a proved overlapping row the address is x + s*y. Its representative
is (x + s*y, 0), requiring the [joint coordinate proof](2026-12-25-joint-coordinate-classes.md)
on the extended row too. Different addresses may still yield the same value.

The product of compatible addresses is a sufficient key. An unproved
path retains the original coordinates. A value under a derivative must
keep its continuous argument. A free index stays in its fold. Captures
retain their identities and come from the current call. Changing the
extent changes the proof. The proof belongs only to the lattice it names.

Arithmetic counts and visit frequencies price the direct and projected
computations. The storage model charges for writes, storage and reads.
Only strict savings justify materialization. Repeated coordinates grant
permission to share work, independently of whether doing so pays.
