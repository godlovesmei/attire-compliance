/** Asosiasi atribut pakaian ke tiap individu `person` berbasis IoA & visibilitas kaki (port 1:1). */

import { ioa } from './geometry.js';
import type { BBox, Detection, PersonBox } from './types.js';

export interface AssociationResult {
  readonly perPerson: Map<number, Detection[]>;
  readonly unassigned: Detection[];
}

/** Assign tiap atribut pakaian ke `PersonBox` dengan IoA tertinggi (>= `minIoA`). */
export function associateAttributesToPersons(
  persons: readonly PersonBox[],
  detections: readonly Detection[],
  minIoA = 0.5
): AssociationResult {
  const perPerson = new Map<number, Detection[]>();
  for (const p of persons) {
    perPerson.set(p.trackId, []);
  }
  const unassigned: Detection[] = [];

  if (persons.length === 0) {
    return { perPerson, unassigned: [...detections] };
  }

  for (const det of detections) {
    let bestTrack: number | null = null;
    let bestScore = 0;

    for (const person of persons) {
      const score = ioa(det.bbox, person.bbox);
      if (score >= minIoA && score > bestScore) {
        bestScore = score;
        bestTrack = person.trackId;
      }
    }

    if (bestTrack !== null) {
      perPerson.get(bestTrack)?.push(det);
    } else {
      unassigned.push(det);
    }
  }

  return { perPerson, unassigned };
}

/** Cek apakah kaki/bagian bawah tubuh person tidak terpotong tepi bawah frame. */
export function isFullBodyVisible(
  personBBox: BBox,
  frameHeight: number,
  bottomEdgeMarginPx = 10
): boolean {
  if (frameHeight <= 0) {
    return false;
  }
  const y2 = personBBox[3];
  return y2 < frameHeight - bottomEdgeMarginPx;
}
