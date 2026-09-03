package com.notificationrouter.model;

/**
 * The 3 discrete routing actions (arms) available to the bandit agent.
 * <ul>
 *   <li>{@link #NOW}: Deliver notification immediately to the user.</li>
 *   <li>{@link #BATCH}: Hold notification and deliver during the user's scheduled batch window.</li>
 *   <li>{@link #MUTE}: Suppress notification delivery entirely.</li>
 * </ul>
 */
public enum Action {
    NOW,
    BATCH,
    MUTE
}
