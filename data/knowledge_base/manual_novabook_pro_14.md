# NovaBook Pro 14 Laptop — User Manual

**Model:** NovaBook Pro 14
**SKU:** `SR-LAP-201`
**Warranty:** 24-Month Limited Store Warranty

## Package Contents

- NovaBook Pro 14 Laptop
- 100W GaN USB-C Power Delivery (PD) Adapter
- Braided USB-C to USB-C 5A Charging Cable (2.0 m)
- Quick Start & Safety Guide

## Technical Specifications

- **Display:** 14.0-inch 2.8K (2880 x 1800) **120 Hz OLED**, 16:10 aspect ratio, 100% DCI-P3, 500 nits peak HDR brightness, factory color-calibrated
- **Processor & Graphics:** 12-core high-efficiency mobile processor with integrated 12-core GPU
- **Memory:** 16 GB or 32 GB LPDDR5X-7500 dual-channel RAM (soldered, non-upgradeable)
- **Storage:** 512 GB or 1 TB PCIe Gen4 NVMe M.2 2280 SSD (single user-accessible M.2 slot)
- **Ports & Connectivity:**
  - **2x Thunderbolt 4 / USB4** (40 Gbps, USB-C Power Delivery up to **100W**, DisplayPort 2.1 Alt Mode)
  - **1x HDMI 2.1** (up to 4K @ 120 Hz)
  - **1x USB-A 3.2 Gen 2** (10 Gbps)
  - **1x UHS-II Full-Size SD Card Reader**
  - **1x 3.5 mm Stereo Headphone/Microphone Combo Jack**
- **Wireless:** **Wi-Fi 7** (802.11be tri-band 2.4/5/6 GHz) and Bluetooth 5.4
- **Battery:** 75 Wh 4-cell lithium-ion battery (up to 16 hours local video playback; fast charges 0–50% in 30 minutes with included 100W adapter)
- **Chassis & Weight:** CNC-milled anodized aluminum unibody, 1.38 kg (3.04 lbs)

## Charging & 80% Battery Conservation Mode

- **USB-C Power Delivery:** Plug the included **100W GaN USB-C adapter** into either of the two left-side Thunderbolt 4 ports. Third-party USB-C PD chargers rated between **65W and 100W** are supported for active operation; lower-wattage 30W–45W chargers will charge the laptop only while powered off or in sleep mode.
- **80% Battery Conservation Mode:** If you keep the NovaBook Pro 14 plugged into AC power at a desk most of the day, enable **80% Battery Conservation Mode** to reduce lithium-ion cell wear:
  - Open **NovaControl Utility** -> **Power** -> **Battery Health** -> toggle **80% Conservation Mode ON**.
  - Alternatively, press `F2` during startup to enter BIOS Setup -> **Power Management** -> set **Charge Limit** to **80%**.
  - You can temporarily override to 100% charge for travel using the "Charge Once to 100%" button in NovaControl Utility.

## External Display Support & Limits

The NovaBook Pro 14 supports simultaneous multi-display workflows alongside its built-in 14-inch OLED screen:

- **Dual External Monitors (Maximum Native):** Connect up to **two external 4K @ 60 Hz monitors** simultaneously (using both Thunderbolt 4 ports, or one Thunderbolt 4 port plus the HDMI 2.1 port) while keeping the built-in display active.
- **Single High-Refresh / High-Resolution Monitor:** Connect one external **4K @ 120 Hz** monitor (via HDMI 2.1 or Thunderbolt 4) or one **6K @ 60 Hz** monitor (via Thunderbolt 4).
- **Three-Monitor Note:** Connecting three native external monitors simultaneously is not supported directly by the integrated GPU; use a certified USB DisplayLink dock if three external displays are required.

## Hard EC Reset & Troubleshooting

### Hard Embedded Controller (EC) Reset
Perform a Hard EC Reset if the laptop will not power on, fails to charge via USB-C, stops detecting Thunderbolt peripherals, or becomes stuck in sleep mode:

1. Shut down the laptop completely (or force shutdown if frozen).
2. Unplug the **100W USB-C charger**, external monitors, USB drives, and SD cards.
3. Press and hold the **Power button continuously for 20 seconds** (the power LED or keyboard backlight may briefly flash).
4. Release the Power button and wait **10 seconds**.
5. Reconnect the 100W USB-C power adapter and press the Power button normally to boot.

### Common Issues
- **External Monitor Flickers or Shows No Signal:** Use a certified Thunderbolt 4 (40 Gbps) cable or Ultra High Speed HDMI 2.1 cable. When running two 4K monitors, verify both are set to **60 Hz** in display settings. Run a Hard EC Reset if a Thunderbolt port stops outputting video.
- **Battery Stops Charging at 80%:** This is normal behavior when **80% Battery Conservation Mode** is enabled in NovaControl Utility or BIOS.
- **Wi-Fi 7 Speeds Lower Than Expected:** Ensure your router has WPA3 security enabled for the 6 GHz band and install the latest wireless driver package via NovaControl Utility.
- **High Fan Noise Under Light Use:** Check NovaControl Utility thermal profile and switch from **Performance** to **Balanced** or **Quiet** mode; keep rear hinge vents unobstructed on flat surfaces.
