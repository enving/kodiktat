// Nur der USB-HID-Empfänger des DJI Mic Mini; keine Tastaturüberwachung.
import Foundation
import IOKit.hid
import CoreGraphics

func report(_ value: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: value) {
        FileHandle.standardOutput.write(data + Data([10]))
    }
}
let manager = IOHIDManagerCreate(kCFAllocatorDefault, IOOptionBits(kIOHIDOptionsTypeNone))
IOHIDManagerSetDeviceMatching(manager, [kIOHIDVendorIDKey: 11427, kIOHIDProductIDKey: 16401] as CFDictionary)
IOHIDManagerRegisterInputValueCallback(manager, { _, result, _, value in
    guard result == kIOReturnSuccess else { return }
    let element = IOHIDValueGetElement(value)
    guard IOHIDElementGetUsagePage(element) == 12, IOHIDElementGetUsage(element) == 233 else { return }
    report(["event": "button", "value": IOHIDValueGetIntegerValue(value),
            "time": ProcessInfo.processInfo.systemUptime])
}, nil)
IOHIDManagerRegisterDeviceRemovalCallback(manager, { _, _, _, _ in report(["event": "reset"]) }, nil)
IOHIDManagerScheduleWithRunLoop(manager, CFRunLoopGetCurrent(), CFRunLoopMode.defaultMode.rawValue)
let status = IOHIDManagerOpen(manager, IOOptionBits(kIOHIDOptionsTypeNone))
guard status == kIOReturnSuccess else {
    FileHandle.standardError.write(Data("DJI-Zugriff fehlgeschlagen: \(status)\n".utf8))
    exit(1)
}
report(["event": "ready", "input_access": CGPreflightListenEventAccess()])
CFRunLoopRun()
