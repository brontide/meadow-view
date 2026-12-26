"""Record presets that smooth irregular camera timestamps without re-encoding."""

# Many cameras send frames with uneven timestamps, and -use_wallclock_as_timestamps
# adds network jitter on top. Browsers follow the timestamps exactly, so playback
# stutters. This is a control loop that learns the frame period of each stream, so
# it works for any frame rate and audio sample rate.
#
# Variables (seconds): 0 = learned period, 1 = smoothed time, 2 = packets since the
# last resync, 3 = time of the last resync, 4 = input time, 5 = error, 6 = arrival
# of the previous packet, 7 = arrival of this packet, 8 = correction for camera clock
# jumps, 9 = scratch
_SMOOTH_TIME = (
    # The arrival is rounded so that the DTS and PTS expressions get the same value
    "st(7,round(time(0)*10)/10);st(4,DTS*TB+ld(8));st(5,ld(4)-ld(1)-ld(0));"
    # The clock of a camera can jump by hours in either direction when it reconnects.
    # Continue from the previous packet, using the arrival to measure the real gap.
    "if(gt(N,0)*(gt(ld(5),10)+lt(ld(5),-2)),"
    "st(9,ld(1)+max(ld(0),ld(7)-ld(6)));"
    "st(8,ld(8)+ld(9)-ld(4));st(4,ld(9));st(5,ld(4)-ld(1)-ld(0)));"
    "st(6,ld(7));"
    # Start over on the first packet and keep the gap when video was lost
    "if(eq(N,0)+gt(ld(5),1),"
    "st(1,ld(4));st(2,0);st(3,ld(4)),"
    # Use the average period for the first 50 packets, then follow it slowly
    "st(2,ld(2)+1);"
    "st(0,max(0.005,if(lt(ld(2),50),(ld(4)-ld(3))/ld(2),ld(0)+0.0006*ld(5))));"
    # Advance by one period and correct 5% of the error, but never go backwards
    "st(1,ld(1)+max(ld(0)+0.05*ld(5),ld(0)/4)));"
    "round(ld(1)/TB)"
)

# Each expression has its own variables. Both follow DTS, and PTS keeps its offset
# from it, so the frame order of streams with B-frames is preserved.
SMOOTH_TIMESTAMPS_ARGS = [
    "-bsf",
    f"setts=dts='{_SMOOTH_TIME}':pts='{_SMOOTH_TIME}+PTS-DTS'",
]

SMOOTH_RECORD_PRESETS = [
    "preset-record-generic",
    "preset-record-generic-audio-aac",
    "preset-record-generic-audio-copy",
]


def smooth_record_presets(presets: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return a "-smooth" variant of each generic stock record preset."""
    return {
        f"{name}-smooth": presets[name] + SMOOTH_TIMESTAMPS_ARGS
        for name in SMOOTH_RECORD_PRESETS
    }
