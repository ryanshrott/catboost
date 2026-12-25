#pragma once

#include <util/generic/noncopyable.h>

extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void* pool);

namespace NMetal {
    // Metal hands out some objects autoreleased, and those keep buffers alive. A thread
    // that belongs to Python or to the command line tool never drains a pool by itself,
    // so without one the GPU memory of every finished training stays until the process
    // exits. Pools of one thread must be nested, which scopes guarantee.
    class TAutoreleasePool: private TNonCopyable {
    public:
        TAutoreleasePool()
            : Pool(objc_autoreleasePoolPush())
        {
        }
        ~TAutoreleasePool() {
            objc_autoreleasePoolPop(Pool);
        }

    private:
        void* const Pool;
    };
}
