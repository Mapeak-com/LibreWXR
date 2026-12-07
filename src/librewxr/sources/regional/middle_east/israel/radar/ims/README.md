# IMS (Israel Meteorological Service) radar

The Bet Dagan C-band radar of the Israel Meteorological Service, read
from the anonymous JSON + PNG endpoints behind the IMS radar page
(`ims.gov.il/he/RadarSatellite`).

## Coverage

| Region   | Footprint                                         |
| -------- | ------------------------------------------------- |
| `ILCOMP` | Israel and surroundings, ~285 km around Bet Dagan |

Bounds are the ones the IMS viewer gives its own Leaflet image overlay
(`RADAR_IMAGE_BOUNDS.IMSRadar` in `radar-satellite.events.js`).

## Cadence & latency

- Native cadence: **5 min**; the listing carries ~2 h of frames.
- A frame is published ~5 min after its data time, so the current slot
  is usually empty and filled on the next cycle.
- Requests snap to the 5-min grid, so the source serves the default
  10-min store grid as well as `LIBREWXR_FETCH_INTERVAL=300`.

## Format

`GET /he/radar_satellite` returns the frame list (`data.types.IMSRadar`,
`forecast_time` in Israel local time, valid files end in `_0.png`) and
the legend (`data.radar_colorbar`, 16 stops from 0.1 to 200 mm/h).

Each frame is a 940x940 palette PNG on a transparent background.  The
operator draws a continuous ramp between the legend stops rather than the
stops alone, so the decoder samples that ramp and maps each colour to the
dBZ of its nearest sample (Marshall-Palmer, Z = 200 R^1.6).

## License & attribution

Site-wide IMS terms of use (ims.gov.il, Hebrew): unless IMS states
otherwise in writing, information on the site may be copied, distributed,
made available to the public, broadcast and used in derivative works.
There is no non-commercial clause and no registration or key.

Conditions:

- **Attribution**, prominently and visibly: the data comes from the
  Israel Meteorological Service, IMS bears no responsibility for the
  data or its use, and IMS is not a party to the publication - worded so
  it does not mislead or harm IMS.  Data processed so that it can not be
  recovered without significant technical effort (non-retrievable value
  added services) is exempt from attribution.
- **No continuity guarantee**: IMS may change the scope, content and
  delivery of the data without notice.  An operator building a
  continuous service has to monitor for gaps and keep a backup at its
  own expense - LibreWXR falls back to the regions below ILCOMP (RRQPE)
  when a frame is missing.
- The user bears sole responsibility for any use; a breach entitles IMS
  to stop providing the data.

The radar endpoints are the ones behind the IMS web viewer, not a
documented API, so their shape can change without notice.
