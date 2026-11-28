import { assertEquals, assertThrows } from "jsr:@std/assert@^1.0.15";
import { describe, it } from "jsr:@std/testing@^1.0.16/bdd";
import { parseCliArgs } from "../cli/parser.ts";
import {
  findCommonAvailableSlots,
  findRawAvailableSlots,
} from "../utils/date-utils.ts";

function at(hour: number, minute: number): Date {
  return new Date(2026, 10, 30, hour, minute, 0, 0);
}

const busyAtOne = [{
  busySlots: [{ start: at(13, 0), end: at(14, 0) }],
}];

function sameMinute(actual: Date, expected: Date): boolean {
  return actual.getTime() === expected.getTime();
}

describe("予定の前後バッファ", () => {
  it("13:00-14:00 の予定に15分足すと、空きは 12:45 までと 14:15 以降", () => {
    const slots = findRawAvailableSlots(
      busyAtOne,
      at(9, 0),
      at(18, 0),
      false,
      undefined,
      false,
      undefined,
      15,
    );

    assertEquals(slots.length, 2);
    assertEquals(sameMinute(slots[0].start, at(9, 0)), true);
    assertEquals(sameMinute(slots[0].end, at(12, 45)), true);
    assertEquals(sameMinute(slots[1].start, at(14, 15)), true);
    assertEquals(sameMinute(slots[1].end, at(18, 0)), true);
  });

  it("バッファなしでは予定の直前直後も空きになる", () => {
    const slots = findRawAvailableSlots(
      busyAtOne,
      at(9, 0),
      at(18, 0),
      false,
    );

    assertEquals(slots.length, 2);
    assertEquals(sameMinute(slots[0].end, at(13, 0)), true);
    assertEquals(sameMinute(slots[1].start, at(14, 0)), true);
  });

  it("会議候補はバッファに重なる枠を出さない", () => {
    const slots = findCommonAvailableSlots(
      busyAtOne,
      at(9, 0),
      at(18, 0),
      60,
      false,
      false,
      undefined,
      15,
    );

    const starts = slots.map((slot) => slot.start.getTime());
    assertEquals(starts.includes(at(11, 30).getTime()), true);
    assertEquals(starts.includes(at(12, 0).getTime()), false);
    assertEquals(starts.includes(at(14, 0).getTime()), false);
    assertEquals(starts.includes(at(14, 30).getTime()), true);

    for (const slot of slots) {
      const endsByBuffer = slot.end.getTime() <= at(12, 45).getTime();
      const startsAfterBuffer = slot.start.getTime() >= at(14, 15).getTime();
      assertEquals(endsByBuffer || startsAfterBuffer, true);
    }
  });

  it("--buffer 15 を読み、不正な値は拒否する", () => {
    const options = parseCliArgs([
      "-p",
      "田中:tanaka@example.com:google",
      "--buffer",
      "15",
    ]);
    assertEquals(options.bufferMinutes, 15);

    const defaults = parseCliArgs(["-p", "田中:tanaka@example.com:google"]);
    assertEquals(defaults.bufferMinutes, 0);

    assertThrows(
      () => parseCliArgs(["-p", "田中:tanaka@example.com:google", "--buffer", "-5"]),
      Error,
      "--buffer",
    );
  });
});
